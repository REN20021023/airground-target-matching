#!/usr/bin/env python3
"""Controlled stress-test & same-state counterfactual evaluation for Ch4 budgeted history.

Reuses experiments_real/ch4_budget_history/run_experiment.py directly on all 7 test scenes
(1,043 frame pairs, 8,330 complete shared GT pairs). Evaluation links and complete GT denominator
are ALWAYS computed from unperturbed observations. Perturbations apply ONLY to cross-view
association costs (clearly tagged as controlled stress tests).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from math import cos, sin, radians
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path('/root/rjy')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments_real.ch4_budget_history.run_experiment import (
    Config,
    HistoryArm,
    SIDES,
    Step,
    TEST_SCENES,
    Tracker,
    adjacency_change,
    current_graph,
    detections,
    edge_changes,
    edge_counts,
    evaluation_edges,
    load_inputs,
    partial_assignment,
    reference_side,
)


def perturb_centers(centers: np.ndarray, dx: float, dy: float, yaw_deg: float) -> np.ndarray:
    if len(centers) == 0 or (dx == 0.0 and dy == 0.0 and yaw_deg == 0.0):
        return centers.copy()
    out = centers.copy()
    pivot = out[:, :2].mean(axis=0)
    th = radians(yaw_deg)
    c, s = cos(th), sin(th)
    rel = out[:, :2] - pivot
    rot_xy = np.column_stack((c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]))
    out[:, :2] = pivot + rot_xy + np.array([dx, dy], dtype=np.float64)
    return out


def run_regime(
    name: str,
    order: dict[str, list[str]],
    records: dict,
    meta: tuple,
    *,
    key_mode: str = 'pred',
    jitter_xy: float = 0.0,
    jitter_yaw_deg: float = 0.0,
    burst_prob: float = 0.0,
    burst_xy: float = 0.0,
    burst_yaw_deg: float = 0.0,
    cost_noise_m: float = 0.0,
    etas: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0),
    seed: int = 42,
):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    base_cfg = Config()
    arm_names = ('no_hist', 'fixed_hist') + tuple(f'budget_eta_{e}' for e in etas)
    arm_totals = {a: Counter() for a in arm_names}
    arm_losses = {a: [] for a in arm_names}
    arm_changed = Counter()
    arm_activated = Counter()
    arm_over_eta = Counter()

    # Same-state counterfactual for primary eta=0.5
    cf_stats = Counter()
    frame_strata_rows = []
    scene_totals = {sc: {a: Counter() for a in arm_names} for sc in order}

    for sc, tokens in order.items():
        trackers = [Tracker(f'{sc}/{s}', base_cfg) for s in SIDES] if key_mode == 'pred' else []
        fixed_arm = HistoryArm('fixed_hist', base_cfg)
        budget_arms = {e: HistoryArm('budget_hist', replace(base_cfg, eta=e)) for e in etas}
        shared_hist = []

        for t in tokens:
            rec = records[t]
            time_us = meta[0][0][t]['timestamp']
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]

            # Unperturbed GT evaluation links (never leaks into matching/tracking)
            links = [reference_side(rec, s, a, tf, o, base_cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            n_gt = len(shared)

            # Same-side causal tracking keys (using each side's own detections/odometry)
            if key_mode == 'pred':
                keys = [tr.update(o, time_us) for tr, o in zip(trackers, obs)]
            else:
                keys = [
                    tuple(f'{sc}/{s}/oracle/{gid}' if gid is not None else None for gid in ss)
                    for s, ss in zip(SIDES, links)
                ]

            # Build cross-view current cost with controlled stress perturbation
            cost_clean, legal = current_graph(*obs)
            dx = dy = dyaw = 0.0
            if jitter_xy > 0.0:
                dx += float(rng.normal(0.0, jitter_xy))
                dy += float(rng.normal(0.0, jitter_xy))
            if jitter_yaw_deg > 0.0:
                dyaw += float(rng.normal(0.0, jitter_yaw_deg))
            if burst_prob > 0.0 and float(rng.random()) < burst_prob:
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                dx += burst_xy * cos(ang)
                dy += burst_xy * sin(ang)
                dyaw += burst_yaw_deg * (1.0 if rng.random() < 0.5 else -1.0)

            if dx != 0.0 or dy != 0.0 or dyaw != 0.0:
                a_pert = perturb_centers(obs[1].centers, dx, dy, dyaw)
                cost = np.linalg.norm(obs[0].centers[:, None, :2] - a_pert[None, :, :2], axis=2)
            else:
                cost = cost_clean.copy()

            if cost_noise_m > 0.0 and cost.size:
                cost = np.maximum(0.0, cost + rng.normal(0.0, cost_noise_m, size=cost.shape))

            x0 = partial_assignment(cost, legal, base_cfg.reject_ground_m, base_cfg.reject_aerial_m)
            step_no = Step(x0)
            step_fix = fixed_arm.step(time_us, cost, legal, x0, *keys)
            step_budgets = {e: arm.step(time_us, cost, legal, x0, *keys) for e, arm in budget_arms.items()}

            # Same-state counterfactual at eta=0.5 whenever budget lowered weight w < lambda_max
            if 0.5 in step_budgets:
                sb = step_budgets[0.5]
                if sb.activated and sb.reads:
                    cf_stats['activated_frames'] += 1
                    r_mat = np.zeros(cost.shape, dtype=np.float64)
                    for edge, rd in sb.reads.items():
                        r_mat[edge] = rd.support
                    cf_fix_pairs = partial_assignment(
                        cost - base_cfg.lambda_max * r_mat, legal,
                        base_cfg.reject_ground_m, base_cfg.reject_aerial_m,
                    )
                    if cf_fix_pairs != sb.pairs:
                        cf_stats['counterfactual_diff_frames'] += 1
                        _, bfp, bfn = edge_counts(sb.pairs, true_edges, n_gt)
                        _, ffp, ffn = edge_counts(cf_fix_pairs, true_edges, n_gt)
                        berr, ferr = bfp + bfn, ffp + ffn
                        if berr < ferr:
                            cf_stats['budget_strictly_better_frames'] += 1
                        elif berr > ferr:
                            cf_stats['budget_strictly_worse_frames'] += 1
                        else:
                            cf_stats['budget_equal_error_frames'] += 1
                        # Relative to counterfactual fixed choice: what did budget prevent/cause?
                        at, rf, af, rt = edge_changes(cf_fix_pairs, sb.pairs, true_edges)
                        cf_stats['budget_prevented_false_or_kept_true'] += at + rf
                        cf_stats['budget_blocked_true_or_kept_false'] += af + rt

            # Relative structure change stratification
            cur_gt_pos = {gid: gt[0][gid]['translation'] for gid in shared}
            if len(shared_hist) >= base_cfg.adjacency_lag_frames:
                rho, _, _ = adjacency_change(shared_hist[-base_cfg.adjacency_lag_frames], cur_gt_pos)
            else:
                rho = None
            shared_hist.append(cur_gt_pos)

            all_steps = {'no_hist': step_no, 'fixed_hist': step_fix}
            for e, sb in step_budgets.items():
                all_steps[f'budget_eta_{e}'] = sb

            f_arm_res = {}
            for aname, st in all_steps.items():
                tp, fp, fn = edge_counts(st.pairs, true_edges, n_gt)
                arm_totals[aname]['tp'] += tp
                arm_totals[aname]['fp'] += fp
                arm_totals[aname]['fn'] += fn
                scene_totals[sc][aname]['tp'] += tp
                scene_totals[sc][aname]['fp'] += fp
                scene_totals[sc][aname]['fn'] += fn
                arm_losses[aname].append(st.loss)
                if st.pairs != x0:
                    arm_changed[aname] += 1
                if st.activated:
                    arm_activated[aname] += 1
                if aname.startswith('budget_eta_'):
                    e_val = float(aname.split('_')[-1])
                    if st.loss > e_val + 1e-9:
                        arm_over_eta[aname] += 1
                elif aname == 'fixed_hist' and st.loss > 0.5 + 1e-9:
                    arm_over_eta[aname] += 1
                f_arm_res[aname] = (tp, fp, fn)

            frame_strata_rows.append({'rho': rho, 'res': f_arm_res})

    def fmt(aname):
        c = arm_totals[aname]
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        losses = arm_losses[aname]
        return {
            'tp': tp, 'fp': fp, 'fn': fn, 'gt_shared': tp + fn,
            'precision': round(prec, 6), 'recall': round(rec, 6), 'micro_f1': round(f1, 6),
            'mean_loss_m': round(statistics.fmean(losses), 6),
            'max_loss_m': round(max(losses), 6),
            'changed_frames': arm_changed[aname],
            'budget_activated_frames': arm_activated[aname],
            'over_eta_frames': arm_over_eta[aname],
        }

    # Stratify by rho
    valid_r = [r['rho'] for r in frame_strata_rows if r['rho'] is not None]
    med_r = statistics.median(valid_r) if valid_r else None
    buckets = {'low_change': [], 'high_change': [], 'undefined': []}
    for r in frame_strata_rows:
        if r['rho'] is None:
            buckets['undefined'].append(r)
        elif r['rho'] <= med_r:
            buckets['low_change'].append(r)
        else:
            buckets['high_change'].append(r)
    strata_out = {}
    for bname, brows in buckets.items():
        ba = {}
        for aname in ('no_hist', 'fixed_hist', 'budget_eta_0.5', 'budget_eta_1.0'):
            if aname not in arm_totals:
                continue
            tp = sum(r['res'][aname][0] for r in brows)
            fp = sum(r['res'][aname][1] for r in brows)
            fn = sum(r['res'][aname][2] for r in brows)
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            ba[aname] = {'tp': tp, 'fp': fp, 'fn': fn, 'micro_f1': round(f1, 6)}
        strata_out[bname] = {'frames': len(brows), 'arms': ba}

    per_scene = {}
    for sc in order:
        ns = TEST_SCENES[sc]
        per_scene[ns] = {}
        for aname in ('no_hist', 'fixed_hist', 'budget_eta_0.5', 'budget_eta_1.0'):
            if aname not in arm_totals:
                continue
            c = scene_totals[sc][aname]
            tp, fp, fn = c['tp'], c['fp'], c['fn']
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            per_scene[ns][aname] = {'tp': tp, 'fp': fp, 'fn': fn, 'micro_f1': round(f1, 6)}

    return {
        'regime': name,
        'key_mode': key_mode,
        'perturbation': {
            'jitter_xy_m': jitter_xy, 'jitter_yaw_deg': jitter_yaw_deg,
            'burst_prob': burst_prob, 'burst_xy_m': burst_xy, 'burst_yaw_deg': burst_yaw_deg,
            'cost_noise_m': cost_noise_m, 'seed': seed,
        },
        'wall_s': round(time.perf_counter() - t0, 3),
        'arms': {a: fmt(a) for a in arm_names},
        'same_state_counterfactual_eta_0_5': dict(cf_stats),
        'strata': strata_out,
        'per_scene': per_scene,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    order, records, meta, coverage = load_inputs(ROOT, None)
    regimes = [
        ('S0_clean_native', dict()),
        ('S1_jitter_0.8m_3deg', dict(jitter_xy=0.8, jitter_yaw_deg=3.0)),
        ('S2_jitter_1.5m_6deg', dict(jitter_xy=1.5, jitter_yaw_deg=6.0)),
        ('S3_jitter_2.5m_10deg', dict(jitter_xy=2.5, jitter_yaw_deg=10.0)),
        ('S4_burst_15pct_3m_12deg', dict(burst_prob=0.15, burst_xy=3.0, burst_yaw_deg=12.0)),
        ('S5_unary_cost_noise_1.2m', dict(cost_noise_m=1.2)),
    ]

    all_out = []
    for key_mode in ('pred', 'oracle'):
        for rname, kw in regimes:
            res = run_regime(rname, order, records, meta, key_mode=key_mode, **kw)
            all_out.append(res)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({'results': all_out}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'WROTE {out_path} ({len(all_out)} runs)')


if __name__ == '__main__':
    main()
