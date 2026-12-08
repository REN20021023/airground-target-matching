#!/usr/bin/env python3
"""Held-out 7-scene (1,043 frame pairs, 8,330 shared GT) apples-to-apples comparison of
Chapter 3 (frozen R-E variants) vs Chapter 4 (fixed & budgeted history) under:
  - D0: Clean native baseline
  - D1: Persistent cross-view pose drift (+1.5m, -1.0m, +6 deg) -> tests Ch3 advantage!
  - D2: Stronger persistent pose drift (+2.0m, +1.5m, +10 deg) -> tests Ch3 advantage!
  - D3: Transient per-frame jitter (sigma=1.5m, 6 deg)         -> tests Ch4 advantage!
  - D4: Intermittent burst corruption (15% x 3.0m, 12 deg)     -> tests Ch4 advantage!

All Ch3 hyperparameters are FROZEN (zero tuning on the 7 test scenes).
Zero GT leakage; complete 8,330 shared GT denominator preserved across all 1,043 frame pairs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from math import cos, sin, radians, fsum
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path('/root/rjy')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/tmp/rjy_work')

from experiments_real.ch3_relation.solve_current_graph import solve_baseline
from experiments_real.ch3_relation.search_near_optimal import search_near_optimal
from experiments_real.ch3_relation.relation_gate import apply_relation_gate
from experiments_real.ch4_budget_history.run_experiment import (
    Config,
    HistoryArm,
    SIDES,
    Step,
    TEST_SCENES,
    Tracker,
    adjacency_change,
    detections,
    edge_changes,
    edge_counts,
    evaluation_edges,
    load_inputs,
    partial_assignment,
    reference_side,
)
from run_ch3_real_and_stress import perturb_aerial_centers, same_side_lidar_distances_3d
from run_ch3_ablation_and_anchor import select_pairwise_common, _pair_dist, _clipped_res


def select_anchor_add_only(
    candidates, baseline_pairs, g_dists, a_dists,
    *, scale_m=2.0, q_min=2, swap_margin=0.05, edge_res_thresh=0.18
):
    """Conservative anchor-consistent extension:
    1) Resolves Type-I swaps via pairwise common support (margin=0.05).
    2) Resolves Type-II missing boundary edges ONLY by verifying geometrically consistent additions
       against >= q_min shared anchor pairs (NEVER drops existing baseline edges, avoiding C1 over-dropping!).
    """
    if len(candidates) <= 1:
        return baseline_pairs, 'single_candidate'
    pw_sel, _ = select_pairwise_common(
        candidates, baseline_pairs, g_dists, a_dists,
        scale_m=scale_m, q_min=q_min, margin=swap_margin,
    )
    s0 = set(pw_sel)
    best_cand = pw_sel
    best_key = (0.0, 0.0)

    for cand in candidates:
        if cand == pw_sel:
            continue
        sc = set(cand)
        if not s0.issubset(sc):
            continue  # strictly add-only relative to pw_sel (never drops baseline edges)
        anchors = sorted(s0)
        if len(anchors) < q_min:
            continue
        added = sorted(sc - s0)
        if not added:
            continue
        net = 0.0
        add_res = []
        ok = True
        for i, j in added:
            vals = []
            for k, l in anchors:
                dg = _pair_dist(g_dists, i, k)
                da = _pair_dist(a_dists, j, l)
                if dg is not None and da is not None:
                    vals.append(_clipped_res(dg, da, scale_m))
            if len(vals) < q_min:
                ok = False
                break
            r = fsum(vals) / len(vals)
            add_res.append(r)
            if r <= edge_res_thresh:
                net += (1.0 - r / edge_res_thresh)
            else:
                ok = False
                break
        if not ok:
            continue
        key = (net, -(fsum(add_res) / len(add_res)))
        if net > 0.25 and key > best_key:
            best_key = key
            best_cand = cand

    if best_cand != baseline_pairs:
        return best_cand, 'anchor_add_selected'
    return baseline_pairs, 'anchor_add_fallback'


def run_head_to_head(
    cond_name: str,
    order: dict[str, list[str]],
    records: dict,
    meta: tuple,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    yaw_deg: float = 0.0,
    jitter_xy: float = 0.0,
    jitter_yaw_deg: float = 0.0,
    burst_prob: float = 0.0,
    burst_xy: float = 0.0,
    burst_yaw_deg: float = 0.0,
    epsilon_m: float = 1.0,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    cfg = Config()
    arms = (
        'current_only',
        'ch3_re_global',
        'ch3_re_pairwise',
        'ch3_re_anchor_add',
        'ch4_fixed_hist',
        'ch4_budget_0.5',
        'ch4_budget_1.0',
    )
    totals = {a: Counter() for a in arms}
    switches = {a: Counter() for a in arms[1:]}
    search_status = Counter()
    strata_rows = []
    t0 = time.perf_counter()
    t_ch3 = 0.0
    t_ch4 = 0.0

    for sc, tokens in order.items():
        trackers = [Tracker(f'{sc}/{s}', cfg) for s in SIDES]
        h_fix = HistoryArm('fixed_hist', cfg)
        h_b05 = HistoryArm('budget_hist', replace(cfg, eta=0.5))
        h_b10 = HistoryArm('budget_hist', replace(cfg, eta=1.0))
        shared_hist = []

        for t in tokens:
            rec = records[t]
            time_us = meta[0][0][t]['timestamp']
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]

            # Unperturbed GT evaluation links
            links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            n_gt = len(shared)

            # Relative structure change
            cur_pos = {gid: gt[0][gid]['translation'] for gid in shared}
            rho = adjacency_change(shared_hist[-10], cur_pos)[0] if len(shared_hist) >= 10 else None
            shared_hist.append(cur_pos)

            # Same-side causal tracking keys
            keys = [tr.update(o, time_us) for tr, o in zip(trackers, obs)]

            # Perturbed cross-view aerial centers (shared by BOTH Ch3 and Ch4!)
            fdx, fdy, fyaw = dx, dy, yaw_deg
            if jitter_xy > 0.0:
                fdx += float(rng.normal(0.0, jitter_xy))
                fdy += float(rng.normal(0.0, jitter_xy))
            if jitter_yaw_deg > 0.0:
                fyaw += float(rng.normal(0.0, jitter_yaw_deg))
            if burst_prob > 0.0 and float(rng.random()) < burst_prob:
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                fdx += burst_xy * cos(ang)
                fdy += burst_xy * sin(ang)
                fyaw += burst_yaw_deg * (1.0 if rng.random() < 0.5 else -1.0)

            a_pert = perturb_aerial_centers(obs[1].centers, fdx, fdy, fyaw)
            ng, na = len(obs[0].ids), len(obs[1].ids)
            cost = np.linalg.norm(obs[0].centers[:, None, :2] - a_pert[None, :, :2], axis=2) if (ng and na) else np.zeros((ng, na))
            legal = np.asarray(obs[0].classes, dtype=str)[:, None] == np.asarray(obs[1].classes, dtype=str)[None, :] if (ng and na) else np.zeros((ng, na), dtype=bool)

            legal_edges = []
            for i in range(ng):
                for j in range(na):
                    if legal[i, j]:
                        legal_edges.append((i, j, float(cost[i, j])))

            # Shared canonical baseline
            base = solve_baseline(
                n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                reject_ground_m=cfg.reject_ground_m, reject_aerial_m=cfg.reject_aerial_m,
            )
            base_set = set(base.pairs)

            # --- Chapter 3 arms ---
            tc0 = time.perf_counter()
            search = search_near_optimal(
                n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                reject_ground_m=cfg.reject_ground_m, reject_aerial_m=cfg.reject_aerial_m,
                baseline_pairs=base.pairs, epsilon_m=epsilon_m,
                max_candidates=128, max_nodes=50000,
            )
            search_status[search.status] += 1
            g_dists = same_side_lidar_distances_3d(obs[0].boxes)
            a_dists = same_side_lidar_distances_3d(obs[1].boxes)
            if search.status == 'complete':
                dec_g = apply_relation_gate(
                    n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                    reject_ground_m=cfg.reject_ground_m, reject_aerial_m=cfg.reject_aerial_m,
                    baseline_pairs=base.pairs, epsilon_m=epsilon_m, cover=search.cover,
                    ground_distances=g_dists, aerial_distances=a_dists,
                    scale_m=2.0, q_min=2, margin=0.05, geometry_qualified=True,
                )
                ch3_glob = set(dec_g.selected) if dec_g.selected is not None else base_set
                ch3_pw = set(select_pairwise_common(search.candidates, base.pairs, g_dists, a_dists, scale_m=2.0, q_min=2, margin=0.05)[0])
                ch3_anc = set(select_anchor_add_only(search.candidates, base.pairs, g_dists, a_dists, scale_m=2.0, q_min=2, swap_margin=0.05)[0])
            else:
                ch3_glob = ch3_pw = ch3_anc = base_set
            t_ch3 += time.perf_counter() - tc0

            # --- Chapter 4 arms ---
            th0 = time.perf_counter()
            s_fix = h_fix.step(time_us, cost, legal, base_set, *keys)
            s_b05 = h_b05.step(time_us, cost, legal, base_set, *keys)
            s_b10 = h_b10.step(time_us, cost, legal, base_set, *keys)
            t_ch4 += time.perf_counter() - th0

            f_map = {
                'current_only': base_set,
                'ch3_re_global': ch3_glob,
                'ch3_re_pairwise': ch3_pw,
                'ch3_re_anchor_add': ch3_anc,
                'ch4_fixed_hist': s_fix.pairs,
                'ch4_budget_0.5': s_b05.pairs,
                'ch4_budget_1.0': s_b10.pairs,
            }
            f_res = {}
            for aname, aset in f_map.items():
                tp, fp, fn = edge_counts(aset, true_edges, n_gt)
                totals[aname]['tp'] += tp
                totals[aname]['fp'] += fp
                totals[aname]['fn'] += fn
                f_res[aname] = (tp, fp, fn)
            for aname in arms[1:]:
                at, rf, af, rt = edge_changes(base_set, f_map[aname], true_edges)
                switches[aname]['corrected'] += at + rf
                switches[aname]['worsened'] += af + rt
                if f_map[aname] != base_set:
                    switches[aname]['changed_frames'] += 1
            strata_rows.append({'rho': rho, 'res': f_res})

    def fmt(c):
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': round(p, 6), 'recall': round(r, 6), 'micro_f1': round(f1, 6)}

    valid_r = [r['rho'] for r in strata_rows if r['rho'] is not None]
    med_r = statistics.median(valid_r) if valid_r else None
    buckets = {'low_change': [], 'high_change': [], 'undefined': []}
    for r in strata_rows:
        if r['rho'] is None:
            buckets['undefined'].append(r)
        elif r['rho'] <= med_r:
            buckets['low_change'].append(r)
        else:
            buckets['high_change'].append(r)
    strata_out = {}
    for bname, brows in buckets.items():
        strata_out[bname] = {'frames': len(brows), 'arms': {}}
        for a in arms:
            tp = sum(x['res'][a][0] for x in brows)
            fp = sum(x['res'][a][1] for x in brows)
            fn = sum(x['res'][a][2] for x in brows)
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            strata_out[bname]['arms'][a] = round(f1, 6)

    return {
        'condition': cond_name,
        'epsilon_m': epsilon_m,
        'search_status': dict(search_status),
        'wall_s': round(time.perf_counter() - t0, 3),
        'ch3_s': round(t_ch3, 3),
        'ch4_s': round(t_ch4, 3),
        'arms': {a: fmt(totals[a]) for a in arms},
        'switches': {a: dict(switches[a]) for a in arms[1:]},
        'strata': strata_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    order, records, meta, _ = load_inputs(ROOT, None)
    conds = [
        ('D0_clean_native', dict()),
        ('D1_persistent_drift_1.8m_6deg', dict(dx=1.5, dy=-1.0, yaw_deg=6.0, epsilon_m=1.5)),
        ('D2_persistent_drift_2.5m_10deg', dict(dx=2.0, dy=1.5, yaw_deg=10.0, epsilon_m=1.5)),
        ('D3_transient_jitter_1.5m_6deg', dict(jitter_xy=1.5, jitter_yaw_deg=6.0, epsilon_m=1.0, seed=42)),
        ('D4_burst_15pct_3m_12deg', dict(burst_prob=0.15, burst_xy=3.0, burst_yaw_deg=12.0, epsilon_m=1.0, seed=42)),
    ]
    res = [run_head_to_head(n, order, records, meta, **kw) for n, kw in conds]
    Path(args.out).write_text(json.dumps({'results': res}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'WROTE {args.out} ({len(res)} conditions)')


if __name__ == '__main__':
    main()
