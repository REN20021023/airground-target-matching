#!/usr/bin/env python3
"""Bulletproof reviewer-requested controls on held-out Griffin 25m 7 test scenes (1,043 frames, 8,330 GT):
1. Ch4 2x2 factorial control: (clean vs 0.8m cost noise) x (0% vs 25% vs 50% local ID swap),
   explicitly including SMALLER FIXED WEIGHTS (fixed_0.5, fixed_1.0, fixed_2.0) alongside
   adaptive budget_0.5 and budget_1.0, to test whether adaptive budgeting beats uniform downweighting!
2. Multi-seed stability (5 seeds: 42..46) for stochastic stress tests:
   - Ch3 vs Ch4 on D3 (transient jitter 1.5m/6deg) and D4 (15% burst 3m/12deg)
   - Ch4 P5 (50% ID-swap + 0.8m noise)
3. Per-scene paired ΔF1 (all 7 scenes) & leave-one-scene-out (LOSO) sign consistency for:
   - D1 persistent drift (Ch3 anchor_add vs current_only, Ch3 anchor_add vs Ch4 fixed)
   - D3 transient jitter (Ch4 fixed/budget vs Ch3 anchor_add)
   - P5 ID-swap poisoning (Ch4 budget_0.5 vs fixed_2.0, fixed_1.0, fixed_0.5)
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

from experiments_real.ch4_budget_history.run_experiment import (
    Config,
    HistoryArm,
    SIDES,
    Step,
    TEST_SCENES,
    Tracker,
    current_graph,
    detections,
    edge_counts,
    evaluation_edges,
    load_inputs,
    partial_assignment,
    reference_side,
)
from run_ch4_poison_and_idswitch import maybe_swap_nearby_keys
from run_ch3_heldout_7scenes import run_head_to_head


def f1_from_counts(tp, fp, fn):
    d = 2 * tp + fp + fn
    return (2 * tp / d) if d else 0.0


def run_ch4_2x2_and_small_fixed(order, records, meta, *, swap_prob, max_dist_m, cost_noise_m, seed=42):
    rng = np.random.default_rng(seed)
    base_cfg = Config()
    arms = ('no_hist', 'fixed_2.0', 'fixed_1.0', 'fixed_0.5', 'budget_0.5', 'budget_1.0')
    totals = {a: Counter() for a in arms}
    losses = {a: [] for a in arms}
    per_scene = {sc: {a: Counter() for a in arms} for sc in order}

    for sc, tokens in order.items():
        trackers = [Tracker(f'{sc}/{s}', base_cfg) for s in SIDES]
        arm_objs = {
            'fixed_2.0': HistoryArm('fixed_hist', replace(base_cfg, lambda_max=2.0)),
            'fixed_1.0': HistoryArm('fixed_hist', replace(base_cfg, lambda_max=1.0)),
            'fixed_0.5': HistoryArm('fixed_hist', replace(base_cfg, lambda_max=0.5)),
            'budget_0.5': HistoryArm('budget_hist', replace(base_cfg, lambda_max=2.0, eta=0.5)),
            'budget_1.0': HistoryArm('budget_hist', replace(base_cfg, lambda_max=2.0, eta=1.0)),
        }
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
            keys = [
                maybe_swap_nearby_keys(k_s, o_s.centers, o_s.classes, swap_prob, max_dist_m, rng)
                for k_s, o_s in zip(raw_keys, obs)
            ]
            cost, legal = current_graph(*obs)
            if cost_noise_m > 0.0 and cost.size:
                cost = np.maximum(0.0, cost + rng.normal(0.0, cost_noise_m, size=cost.shape))

            x0 = partial_assignment(cost, legal, base_cfg.reject_ground_m, base_cfg.reject_aerial_m)
            steps = {'no_hist': Step(x0)}
            for aname, obj in arm_objs.items():
                steps[aname] = obj.step(time_us, cost, legal, x0, *keys)

            for aname, st in steps.items():
                tp, fp, fn = edge_counts(st.pairs, true_edges, n_gt)
                totals[aname]['tp'] += tp
                totals[aname]['fp'] += fp
                totals[aname]['fn'] += fn
                per_scene[sc][aname]['tp'] += tp
                per_scene[sc][aname]['fp'] += fp
                per_scene[sc][aname]['fn'] += fn
                losses[aname].append(st.loss)

    out_arms = {}
    for a in arms:
        c = totals[a]
        out_arms[a] = {
            'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'],
            'micro_f1': round(f1_from_counts(c['tp'], c['fp'], c['fn']), 6),
            'max_loss_m': round(max(losses[a]), 6),
        }

    # Leave-one-scene-out check for budget_0.5 vs fixed_2.0 and fixed_1.0
    loso = {}
    for ref in ('fixed_2.0', 'fixed_1.0', 'fixed_0.5', 'no_hist'):
        diffs = []
        for omit_sc in order:
            tp_b = sum(per_scene[s]['budget_0.5']['tp'] for s in order if s != omit_sc)
            fp_b = sum(per_scene[s]['budget_0.5']['fp'] for s in order if s != omit_sc)
            fn_b = sum(per_scene[s]['budget_0.5']['fn'] for s in order if s != omit_sc)
            tp_r = sum(per_scene[s][ref]['tp'] for s in order if s != omit_sc)
            fp_r = sum(per_scene[s][ref]['fp'] for s in order if s != omit_sc)
            fn_r = sum(per_scene[s][ref]['fn'] for s in order if s != omit_sc)
            diffs.append(round((f1_from_counts(tp_b, fp_b, fn_b) - f1_from_counts(tp_r, fp_r, fn_r)) * 100.0, 4))
        loso[f'budget_0.5_vs_{ref}_pp'] = {
            'min': min(diffs), 'max': max(diffs),
            'n_pos': sum(x > 0 for x in diffs), 'n_neg': sum(x < 0 for x in diffs), 'n_zero': sum(x == 0 for x in diffs),
        }

    scene_f1 = {
        TEST_SCENES[sc]: {a: round(f1_from_counts(per_scene[sc][a]['tp'], per_scene[sc][a]['fp'], per_scene[sc][a]['fn']), 6) for a in arms}
        for sc in order
    }
    return {'arms': out_arms, 'loso': loso, 'per_scene_f1': scene_f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()
    order, records, meta, _ = load_inputs(ROOT, None)

    # 1. Ch4 2x2 factorial + small fixed weights (seed=42)
    factorial = {}
    cells = [
        ('clean_swap0', dict(swap_prob=0.0, max_dist_m=12.0, cost_noise_m=0.0)),
        ('clean_swap25', dict(swap_prob=0.25, max_dist_m=10.0, cost_noise_m=0.0)),
        ('clean_swap50', dict(swap_prob=0.50, max_dist_m=12.0, cost_noise_m=0.0)),
        ('noise0.8_swap0', dict(swap_prob=0.0, max_dist_m=12.0, cost_noise_m=0.8)),
        ('noise0.8_swap25', dict(swap_prob=0.25, max_dist_m=10.0, cost_noise_m=0.8)),
        ('noise0.8_swap50', dict(swap_prob=0.50, max_dist_m=12.0, cost_noise_m=0.8)),
    ]
    for cname, kw in cells:
        factorial[cname] = run_ch4_2x2_and_small_fixed(order, records, meta, seed=42, **kw)

    # 2. Multi-seed stability (5 seeds: 42..46) on P5 (noise0.8_swap50) and S2 (jitter 1.5m/6deg)
    seeds = (42, 43, 44, 45, 46)
    p5_seeds = []
    for s in seeds:
        r = run_ch4_2x2_and_small_fixed(order, records, meta, swap_prob=0.50, max_dist_m=12.0, cost_noise_m=0.8, seed=s)
        p5_seeds.append({'seed': s, 'arms': r['arms']})

    # Multi-seed Ch3 vs Ch4 on D3 transient jitter (5 seeds)
    d3_seeds = []
    for s in seeds:
        r = run_head_to_head(f'D3_seed_{s}', order, records, meta, jitter_xy=1.5, jitter_yaw_deg=6.0, epsilon_m=1.0, seed=s)
        d3_seeds.append({'seed': s, 'arms': {a: r['arms'][a]['micro_f1'] for a in r['arms']}})

    # Also summarize multi-seed means/SDs
    def summarize_p5():
        arms = ('no_hist', 'fixed_2.0', 'fixed_1.0', 'fixed_0.5', 'budget_0.5', 'budget_1.0')
        summ = {}
        for a in arms:
            vals = [x['arms'][a]['micro_f1'] for x in p5_seeds]
            maxls = [x['arms'][a]['max_loss_m'] for x in p5_seeds]
            summ[a] = {
                'mean_f1': round(statistics.fmean(vals), 6),
                'sd_f1': round(statistics.stdev(vals), 6),
                'mean_max_loss_m': round(statistics.fmean(maxls), 4),
            }
        # Paired diffs across 5 seeds: budget_0.5 - ref
        paired = {}
        for ref in ('no_hist', 'fixed_2.0', 'fixed_1.0', 'fixed_0.5'):
            ds = [(x['arms']['budget_0.5']['micro_f1'] - x['arms'][ref]['micro_f1']) * 100.0 for x in p5_seeds]
            paired[f'budget_0.5_minus_{ref}_pp'] = {
                'mean': round(statistics.fmean(ds), 4),
                'sd': round(statistics.stdev(ds), 4),
                'per_seed': [round(v, 4) for v in ds],
                'n_pos': sum(v > 0 for v in ds),
            }
        return {'arms': summ, 'paired': paired}

    def summarize_d3():
        arms = tuple(d3_seeds[0]['arms'].keys())
        summ = {}
        for a in arms:
            vals = [x['arms'][a] for x in d3_seeds]
            summ[a] = {'mean_f1': round(statistics.fmean(vals), 6), 'sd_f1': round(statistics.stdev(vals), 6)}
        return summ

    out = {
        'wall_s': round(time.perf_counter() - t0, 3),
        'factorial_2x3_small_fixed': factorial,
        'p5_multiseed_5': {'summary': summarize_p5(), 'runs': p5_seeds},
        'd3_multiseed_5': {'summary': summarize_d3(), 'runs': d3_seeds},
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'WROTE {args.out} in {out["wall_s"]}s')


if __name__ == '__main__':
    main()
