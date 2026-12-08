#!/usr/bin/env python3
"""Ch4 Regime II Stress Test: Local-Tracker ID-Swap / History-Poisoning on Griffin 25m 7 test scenes.

Tests the exact theoretical protective role of budgeted history (budget_hist) vs fixed history (fixed_hist)
when same-side local tracking keys suffer realistic ID swaps (e.g., dense traffic/occlusion switches)
so previously refreshed cross-view records point to the WRONG current object!
Zero GT leakage; full 8,330 shared GT denominator preserved across all 1,043 frame pairs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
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
    Tracker,
    current_graph,
    detections,
    edge_changes,
    edge_counts,
    evaluation_edges,
    load_inputs,
    partial_assignment,
    reference_side,
)


def maybe_swap_nearby_keys(keys: tuple, centers: np.ndarray, classes: tuple, swap_prob: float, max_dist_m: float, rng) -> tuple:
    """With probability swap_prob, swap the local track keys of a same-class pair within max_dist_m
    (simulating a realistic local-tracker ID switch during proximity/crossing)."""
    if swap_prob <= 0.0 or len(keys) < 2:
        return keys
    keys_list = list(keys)
    n = len(keys_list)
    # Find closest eligible same-class pair
    pairs = []
    for i in range(n):
        if keys_list[i] is None:
            continue
        for k in range(i + 1, n):
            if keys_list[k] is None or classes[i] != classes[k]:
                continue
            d = float(np.linalg.norm(centers[i, :2] - centers[k, :2]))
            if d <= max_dist_m:
                pairs.append((d, i, k))
    if not pairs:
        return keys
    pairs.sort()
    swapped = set()
    for d, i, k in pairs:
        if i in swapped or k in swapped:
            continue
        if float(rng.random()) < swap_prob:
            keys_list[i], keys_list[k] = keys_list[k], keys_list[i]
            swapped.add(i)
            swapped.add(k)
    return tuple(keys_list)


def run_idswap_regime(
    name: str,
    order: dict[str, list[str]],
    records: dict,
    meta: tuple,
    *,
    swap_prob: float,
    max_dist_m: float = 8.0,
    cost_noise_m: float = 0.0,
    etas: tuple[float, ...] = (0.25, 0.5, 1.0),
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    base_cfg = Config()
    arm_names = ('no_hist', 'fixed_hist') + tuple(f'budget_eta_{e}' for e in etas)
    totals = {a: Counter() for a in arm_names}
    losses = {a: [] for a in arm_names}
    changed = Counter()
    activated = Counter()
    over_eta = Counter()
    cf = Counter()
    swaps_applied = 0
    t0 = time.perf_counter()

    for sc, tokens in order.items():
        trackers = [Tracker(f'{sc}/{s}', base_cfg) for s in SIDES]
        fixed_arm = HistoryArm('fixed_hist', base_cfg)
        budget_arms = {e: HistoryArm('budget_hist', replace(base_cfg, eta=e)) for e in etas}

        for t in tokens:
            rec = records[t]
            time_us = meta[0][0][t]['timestamp']
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]

            links = [reference_side(rec, s, a, tf, o, base_cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            n_gt = len(shared)

            raw_keys = [tr.update(o, time_us) for tr, o in zip(trackers, obs)]
            # Apply controlled ID-swap perturbation to local keys
            keys = []
            for k_side, o_side in zip(raw_keys, obs):
                new_k = maybe_swap_nearby_keys(k_side, o_side.centers, o_side.classes, swap_prob, max_dist_m, rng)
                if new_k != k_side:
                    swaps_applied += 1
                keys.append(new_k)

            cost, legal = current_graph(*obs)
            if cost_noise_m > 0.0 and cost.size:
                cost = np.maximum(0.0, cost + rng.normal(0.0, cost_noise_m, size=cost.shape))

            x0 = partial_assignment(cost, legal, base_cfg.reject_ground_m, base_cfg.reject_aerial_m)
            step_no = Step(x0)
            step_fix = fixed_arm.step(time_us, cost, legal, x0, *keys)
            step_budgets = {e: arm.step(time_us, cost, legal, x0, *keys) for e, arm in budget_arms.items()}

            # Same-state counterfactual at eta=0.5
            sb = step_budgets[0.5]
            if sb.activated and sb.reads:
                cf['activated_frames'] += 1
                r_mat = np.zeros(cost.shape, dtype=np.float64)
                for edge, rd in sb.reads.items():
                    r_mat[edge] = rd.support
                cf_fix = partial_assignment(
                    cost - base_cfg.lambda_max * r_mat, legal,
                    base_cfg.reject_ground_m, base_cfg.reject_aerial_m,
                )
                if cf_fix != sb.pairs:
                    cf['cf_diff_frames'] += 1
                    _, bfp, bfn = edge_counts(sb.pairs, true_edges, n_gt)
                    _, ffp, ffn = edge_counts(cf_fix, true_edges, n_gt)
                    if (bfp + bfn) < (ffp + ffn):
                        cf['budget_strictly_better_frames'] += 1
                    elif (bfp + bfn) > (ffp + ffn):
                        cf['budget_strictly_worse_frames'] += 1
                    else:
                        cf['budget_equal_frames'] += 1
                    at, rf, af, rt = edge_changes(cf_fix, sb.pairs, true_edges)
                    cf['budget_saved_edges'] += at + rf
                    cf['budget_hurt_edges'] += af + rt

            all_steps = {'no_hist': step_no, 'fixed_hist': step_fix}
            for e, s_b in step_budgets.items():
                all_steps[f'budget_eta_{e}'] = s_b
            for aname, st in all_steps.items():
                tp, fp, fn = edge_counts(st.pairs, true_edges, n_gt)
                totals[aname]['tp'] += tp
                totals[aname]['fp'] += fp
                totals[aname]['fn'] += fn
                losses[aname].append(st.loss)
                if st.pairs != x0:
                    changed[aname] += 1
                if st.activated:
                    activated[aname] += 1
                if aname.startswith('budget_eta_'):
                    ev = float(aname.split('_')[-1])
                    if st.loss > ev + 1e-9:
                        over_eta[aname] += 1
                elif aname == 'fixed_hist' and st.loss > 0.5 + 1e-9:
                    over_eta[aname] += 1

    def fmt(a):
        c = totals[a]
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        return {
            'tp': tp, 'fp': fp, 'fn': fn, 'micro_f1': round(f1, 6),
            'mean_loss_m': round(statistics.fmean(losses[a]), 6),
            'max_loss_m': round(max(losses[a]), 6),
            'changed_frames': changed[a],
            'activated_frames': activated[a],
            'over_eta_frames': over_eta[a],
        }

    return {
        'regime': name,
        'swap_prob': swap_prob,
        'max_dist_m': max_dist_m,
        'cost_noise_m': cost_noise_m,
        'swaps_applied_side_frames': swaps_applied,
        'wall_s': round(time.perf_counter() - t0, 3),
        'arms': {a: fmt(a) for a in arm_names},
        'same_state_cf_eta_0_5': dict(cf),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    order, records, meta, _ = load_inputs(ROOT, None)
    regimes = [
        ('P1_idswap_10pct_clean_cost', dict(swap_prob=0.10, max_dist_m=8.0, cost_noise_m=0.0)),
        ('P2_idswap_25pct_clean_cost', dict(swap_prob=0.25, max_dist_m=10.0, cost_noise_m=0.0)),
        ('P3_idswap_50pct_clean_cost', dict(swap_prob=0.50, max_dist_m=12.0, cost_noise_m=0.0)),
        ('P4_idswap_25pct_plus_noise_0.8m', dict(swap_prob=0.25, max_dist_m=10.0, cost_noise_m=0.8)),
        ('P5_idswap_50pct_plus_noise_0.8m', dict(swap_prob=0.50, max_dist_m=12.0, cost_noise_m=0.8)),
    ]
    res = [run_idswap_regime(n, order, records, meta, **kw) for n, kw in regimes]
    Path(args.out).write_text(json.dumps({'results': res}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'WROTE {args.out} ({len(res)} regimes)')


if __name__ == '__main__':
    main()
