#!/usr/bin/env python3
"""Diagnostic on held-out 7 test scenes (1,043 frames, 8,330 full GT):
What happens when BOTH persistent cross-view pose drift AND transient per-frame jitter occur
simultaneously (D5_mixed: +1.5m/-1.0m/+6deg drift + sigma=1.0m/4deg jitter)?
Compares:
  1. current_only (X^0)
  2. ch3_re_anchor_add (Ch3 alone)
  3. ch4_budget_1.0 (Ch4 alone)
  4. ch4_fixed_hist (Ch4 fixed alone)
  5. combined_ch4_then_ch3 (apply Ch4 budgeted history -> then Ch3 anchor_add on complete near-optimal set of current graph?
     More cleanly: apply Ch3 relation disambiguation to obtain improved current anchor, OR use Ch4 adjusted cost matrix
     for Ch3 near-optimal search! We test BOTH clean non-leaking variants:
       - comb_ch3_feed_ch4: Ch3 output replaces X^0 as the independent current match inside Ch4 refresh/budget? Wait:
         keep Ch4's exact X^0 budget invariant intact by doing:
         (A) comb_ch4_cost_then_ch3_anchor: run Ch4 budgeted history to get adjusted cost C' = C - w*r, solve baseline X_hist,
             then run Ch3 near-optimal search + anchor_add on C' (respects both historical memory AND rigid-body topology!).
         (B) comb_ch3_anchor_plus_ch4_hist: run Ch3 anchor_add on C to get X_rel, and run Ch4 budgeted history independently,
             taking union/priority? No, (A) is a single principled unified objective! Let's test (A) with budget_1.0 and budget_0.5!)
Zero GT leakage; full 8,330 GT denominator preserved across all 1,043 frame pairs.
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
sys.path.insert(0, '/tmp/rjy_work')

from experiments_real.ch3_relation.solve_current_graph import solve_baseline
from experiments_real.ch3_relation.search_near_optimal import search_near_optimal
from experiments_real.ch4_budget_history.run_experiment import (
    Config,
    HistoryArm,
    SIDES,
    Tracker,
    detections,
    edge_counts,
    evaluation_edges,
    load_inputs,
    partial_assignment,
    reference_side,
)
from run_ch3_real_and_stress import perturb_aerial_centers, same_side_lidar_distances_3d
from run_ch3_heldout_7scenes import select_anchor_add_only


def f1_of(tp, fp, fn):
    d = 2 * tp + fp + fn
    return (2 * tp / d) if d else 0.0


def run_mixed(order, records, meta, *, dx=1.5, dy=-1.0, yaw_deg=6.0, jitter_xy=1.0, jitter_yaw=4.0, epsilon_m=1.5, seed=42):
    rng = np.random.default_rng(seed)
    cfg = Config()
    arms = ('current_only', 'ch3_anchor_add', 'ch4_budget_0.5', 'ch4_budget_1.0', 'ch4_fixed_2.0', 'comb_b1.0_then_ch3')
    totals = {a: Counter() for a in arms}
    search_st = Counter()
    t0 = time.perf_counter()

    for sc, tokens in order.items():
        trackers = [Tracker(f'{sc}/{s}', cfg) for s in SIDES]
        h_b05 = HistoryArm('budget_hist', replace(cfg, eta=0.5))
        h_b10 = HistoryArm('budget_hist', replace(cfg, eta=1.0))
        h_fix = HistoryArm('fixed_hist', cfg)
        h_comb = HistoryArm('budget_hist', replace(cfg, eta=1.0))

        for t in tokens:
            rec = records[t]
            time_us = meta[0][0][t]['timestamp']
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]
            links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            n_gt = len(shared)

            keys = [tr.update(o, time_us) for tr, o in zip(trackers, obs)]

            fdx = dx + (float(rng.normal(0.0, jitter_xy)) if jitter_xy > 0 else 0.0)
            fdy = dy + (float(rng.normal(0.0, jitter_xy)) if jitter_xy > 0 else 0.0)
            fyaw = yaw_deg + (float(rng.normal(0.0, jitter_yaw)) if jitter_yaw > 0 else 0.0)
            a_pert = perturb_aerial_centers(obs[1].centers, fdx, fdy, fyaw)

            ng, na = len(obs[0].ids), len(obs[1].ids)
            cost = np.linalg.norm(obs[0].centers[:, None, :2] - a_pert[None, :, :2], axis=2) if (ng and na) else np.zeros((ng, na))
            legal = np.asarray(obs[0].classes, dtype=str)[:, None] == np.asarray(obs[1].classes, dtype=str)[None, :] if (ng and na) else np.zeros((ng, na), dtype=bool)
            legal_edges = [(i, j, float(cost[i, j])) for i in range(ng) for j in range(na) if legal[i, j]]

            base = solve_baseline(n_ground=ng, n_aerial=na, legal_edges=legal_edges, reject_ground_m=2.0, reject_aerial_m=2.0)
            base_set = set(base.pairs)

            # Ch3 alone
            g_dists = same_side_lidar_distances_3d(obs[0].boxes)
            a_dists = same_side_lidar_distances_3d(obs[1].boxes)
            s_ch3 = search_near_optimal(
                n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                reject_ground_m=2.0, reject_aerial_m=2.0,
                baseline_pairs=base.pairs, epsilon_m=epsilon_m,
                max_candidates=128, max_nodes=50000,
            )
            ch3_set = set(select_anchor_add_only(s_ch3.candidates, base.pairs, g_dists, a_dists, scale_m=2.0, q_min=2, swap_margin=0.05)[0]) if s_ch3.status == 'complete' else base_set

            # Ch4 arms alone
            st_b05 = h_b05.step(time_us, cost, legal, base_set, *keys)
            st_b10 = h_b10.step(time_us, cost, legal, base_set, *keys)
            st_fix = h_fix.step(time_us, cost, legal, base_set, *keys)

            # Combined: use h_comb's frozen budgeted adjusted cost C_adj = max(0, C - w*r) for Ch3 search + anchor_add
            st_c = h_comb.step(time_us, cost, legal, base_set, *keys)
            adj_cost = cost.copy()
            if st_c.weight > 0 and st_c.reads:
                for (i, j), rd in st_c.reads.items():
                    adj_cost[i, j] = max(0.0, adj_cost[i, j] - st_c.weight * rd.support)
            adj_edges = [(i, j, float(adj_cost[i, j])) for i in range(ng) for j in range(na) if legal[i, j]]
            adj_base = solve_baseline(n_ground=ng, n_aerial=na, legal_edges=adj_edges, reject_ground_m=2.0, reject_aerial_m=2.0)
            s_comb = search_near_optimal(
                n_ground=ng, n_aerial=na, legal_edges=adj_edges,
                reject_ground_m=2.0, reject_aerial_m=2.0,
                baseline_pairs=adj_base.pairs, epsilon_m=epsilon_m,
                max_candidates=128, max_nodes=50000,
            )
            search_st[s_comb.status] += 1
            comb_set = set(select_anchor_add_only(s_comb.candidates, adj_base.pairs, g_dists, a_dists, scale_m=2.0, q_min=2, swap_margin=0.05)[0]) if s_comb.status == 'complete' else set(adj_base.pairs)

            for aname, aset in [
                ('current_only', base_set),
                ('ch3_anchor_add', ch3_set),
                ('ch4_budget_0.5', st_b05.pairs),
                ('ch4_budget_1.0', st_b10.pairs),
                ('ch4_fixed_2.0', st_fix.pairs),
                ('comb_b1.0_then_ch3', comb_set),
            ]:
                tp, fp, fn = edge_counts(aset, true_edges, n_gt)
                totals[aname]['tp'] += tp
                totals[aname]['fp'] += fp
                totals[aname]['fn'] += fn

    bf1 = f1_of(totals['current_only']['tp'], totals['current_only']['fp'], totals['current_only']['fn'])
    out_arms = {}
    for a in arms:
        c = totals[a]
        f1 = f1_of(c['tp'], c['fp'], c['fn'])
        out_arms[a] = {'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'], 'micro_f1': round(f1, 6), 'dF1_pp': round((f1 - bf1) * 100.0, 4)}
    return {'seed': seed, 'wall_s': round(time.perf_counter() - t0, 3), 'comb_search_status': dict(search_st), 'arms': out_arms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    order, records, meta, _ = load_inputs(ROOT, None)
    runs = [run_mixed(order, records, meta, seed=s) for s in (42, 43, 44)]
    arms = tuple(runs[0]['arms'].keys())
    summ = {}
    bmean = statistics.fmean(r['arms']['current_only']['micro_f1'] for r in runs)
    for a in arms:
        vals = [r['arms'][a]['micro_f1'] for r in runs]
        m = statistics.fmean(vals)
        summ[a] = {'mean_f1': round(m, 6), 'sd_f1': round(statistics.stdev(vals), 6), 'dF1_pp': round((m - bmean) * 100.0, 4)}
    Path(args.out).write_text(json.dumps({'summary_3seeds': summ, 'runs': runs}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'WROTE {args.out}')


if __name__ == '__main__':
    main()
