#!/usr/bin/env python3
"""Final precision controls requested in gpt_review_2.md:
1. Ch3 held-out 7-scene (D1, D2, D3) detailed breakdown:
   - Output edge count (TP+FP), delta TP/FP/FN, support size, per-scene ΔF1 (all 7 scenes) & LOSO
   - Equal-cardinality relation rerank control (re_equal_card: only compares candidates with |M| == |M0|)
     to verify whether Ch3 gains come from genuine edge swaps vs cardinality changes!
2. Ch4 2x2 same-snapshot one-step branch control (non-writeback counterfactual from clean history snapshot):
   (current clean vs current jitter 1.5m/6deg) x (history keys clean vs 50% nearby ID swap),
   comparing no_hist / fixed_2.0 / fixed_1.0 / fixed_0.5 / budget_0.5 / budget_1.0 on the EXACT SAME frozen snapshot!
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from math import fsum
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
    current_graph,
    detections,
    edge_counts,
    evaluation_edges,
    load_inputs,
    partial_assignment,
    reference_side,
)
from run_ch3_real_and_stress import perturb_aerial_centers, same_side_lidar_distances_3d
from run_ch3_ablation_and_anchor import select_pairwise_common
from run_ch3_heldout_7scenes import select_anchor_add_only
from run_ch4_poison_and_idswitch import maybe_swap_nearby_keys


def f1_of(tp, fp, fn):
    d = 2 * tp + fp + fn
    return (2 * tp / d) if d else 0.0


def run_ch3_equal_card_and_loso(order, records, meta, cond_name, *, dx=0.0, dy=0.0, yaw_deg=0.0, jitter_xy=0.0, jitter_yaw_deg=0.0, epsilon_m=1.5, seed=42):
    rng = np.random.default_rng(seed)
    cfg = Config()
    arms = ('current_only', 're_global', 're_equal_card_pw', 're_pairwise', 're_anchor_add')
    totals = {a: Counter() for a in arms}
    per_scene = {sc: {a: Counter() for a in arms} for sc in order}
    support_sizes_global = []
    cand_counts = []

    for sc, tokens in order.items():
        for t in tokens:
            rec = records[t]
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]
            links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            n_gt = len(shared)

            fdx, fdy, fyaw = dx, dy, yaw_deg
            if jitter_xy > 0.0:
                fdx += float(rng.normal(0.0, jitter_xy))
                fdy += float(rng.normal(0.0, jitter_xy))
            if jitter_yaw_deg > 0.0:
                fyaw += float(rng.normal(0.0, jitter_yaw_deg))
            a_pert = perturb_aerial_centers(obs[1].centers, fdx, fdy, fyaw)
            ng, na = len(obs[0].ids), len(obs[1].ids)
            cost = np.linalg.norm(obs[0].centers[:, None, :2] - a_pert[None, :, :2], axis=2) if (ng and na) else np.zeros((ng, na))
            legal = np.asarray(obs[0].classes, dtype=str)[:, None] == np.asarray(obs[1].classes, dtype=str)[None, :] if (ng and na) else np.zeros((ng, na), dtype=bool)
            legal_edges = [(i, j, float(cost[i, j])) for i in range(ng) for j in range(na) if legal[i, j]]

            base = solve_baseline(n_ground=ng, n_aerial=na, legal_edges=legal_edges, reject_ground_m=2.0, reject_aerial_m=2.0)
            search = search_near_optimal(
                n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                reject_ground_m=2.0, reject_aerial_m=2.0,
                baseline_pairs=base.pairs, epsilon_m=epsilon_m,
                max_candidates=128, max_nodes=50000,
            )
            g_dists = same_side_lidar_distances_3d(obs[0].boxes)
            a_dists = same_side_lidar_distances_3d(obs[1].boxes)
            base_set = set(base.pairs)

            if search.status == 'complete':
                cand_counts.append(len(search.candidates))
                dec_g = apply_relation_gate(
                    n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                    reject_ground_m=2.0, reject_aerial_m=2.0,
                    baseline_pairs=base.pairs, epsilon_m=epsilon_m, cover=search.cover,
                    ground_distances=g_dists, aerial_distances=a_dists,
                    scale_m=2.0, q_min=2, margin=0.05, geometry_qualified=True,
                )
                if dec_g.support is not None:
                    support_sizes_global.append(len(dec_g.support))
                g_set = set(dec_g.selected) if dec_g.selected is not None else base_set

                # Equal-cardinality control: restrict candidate pool to |c| == |base.pairs|
                eq_cands = tuple(c for c in search.candidates if len(c) == len(base.pairs))
                eq_set = set(select_pairwise_common(eq_cands, base.pairs, g_dists, a_dists, scale_m=2.0, q_min=2, margin=0.05)[0])
                pw_set = set(select_pairwise_common(search.candidates, base.pairs, g_dists, a_dists, scale_m=2.0, q_min=2, margin=0.05)[0])
                anc_set = set(select_anchor_add_only(search.candidates, base.pairs, g_dists, a_dists, scale_m=2.0, q_min=2, swap_margin=0.05)[0])
            else:
                g_set = eq_set = pw_set = anc_set = base_set

            for aname, aset in [
                ('current_only', base_set), ('re_global', g_set),
                ('re_equal_card_pw', eq_set), ('re_pairwise', pw_set), ('re_anchor_add', anc_set),
            ]:
                tp, fp, fn = edge_counts(aset, true_edges, n_gt)
                totals[aname]['tp'] += tp
                totals[aname]['fp'] += fp
                totals[aname]['fn'] += fn
                totals[aname]['out_edges'] += len(aset)
                per_scene[sc][aname]['tp'] += tp
                per_scene[sc][aname]['fp'] += fp
                per_scene[sc][aname]['fn'] += fn

    out_arms = {}
    btp, bfp, bfn = totals['current_only']['tp'], totals['current_only']['fp'], totals['current_only']['fn']
    bf1 = f1_of(btp, bfp, bfn)
    for a in arms:
        c = totals[a]
        f1 = f1_of(c['tp'], c['fp'], c['fn'])
        out_arms[a] = {
            'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'], 'out_edges': c['out_edges'],
            'dTP': c['tp'] - btp, 'dFP': c['fp'] - bfp, 'dFN': c['fn'] - bfn,
            'micro_f1': round(f1, 6), 'dF1_pp': round((f1 - bf1) * 100.0, 4),
        }

    # Per-scene and LOSO for re_anchor_add and re_equal_card_pw vs current_only
    scene_diffs = {}
    for sc in order:
        ns = TEST_SCENES[sc]
        cb = per_scene[sc]['current_only']
        sb_f1 = f1_of(cb['tp'], cb['fp'], cb['fn'])
        scene_diffs[ns] = {
            a: round((f1_of(per_scene[sc][a]['tp'], per_scene[sc][a]['fp'], per_scene[sc][a]['fn']) - sb_f1) * 100.0, 4)
            for a in arms[1:]
        }

    loso = {}
    for a in ('re_global', 're_equal_card_pw', 're_pairwise', 're_anchor_add'):
        ds = []
        for omit in order:
            tp_a = sum(per_scene[s][a]['tp'] for s in order if s != omit)
            fp_a = sum(per_scene[s][a]['fp'] for s in order if s != omit)
            fn_a = sum(per_scene[s][a]['fn'] for s in order if s != omit)
            tp_b = sum(per_scene[s]['current_only']['tp'] for s in order if s != omit)
            fp_b = sum(per_scene[s]['current_only']['fp'] for s in order if s != omit)
            fn_b = sum(per_scene[s]['current_only']['fn'] for s in order if s != omit)
            ds.append(round((f1_of(tp_a, fp_a, fn_a) - f1_of(tp_b, fp_b, fn_b)) * 100.0, 4))
        loso[f'{a}_vs_base_pp'] = {'min': min(ds), 'max': max(ds), 'n_pos': sum(x > 0 for x in ds), 'n_neg': sum(x < 0 for x in ds)}

    return {
        'condition': cond_name,
        'mean_candidates': round(statistics.fmean(cand_counts), 2) if cand_counts else 0.0,
        'mean_global_support': round(statistics.fmean(support_sizes_global), 2) if support_sizes_global else 0.0,
        'arms': out_arms,
        'per_scene_dF1_pp': scene_diffs,
        'loso': loso,
    }


def run_ch4_2x2_same_snapshot(order, records, meta, seed=42):
    """True 2x2 non-writeback same-snapshot counterfactual:
    Maintains ONE clean reference history arm on unperturbed past frames; at every frame t,
    forks the EXACT SAME frozen history records into 4 cells:
      (cur_clean vs cur_jitter 1.5m/6deg) x (keys_clean vs keys_swap50)
    and evaluates no_hist, fixed_2.0, fixed_1.0, fixed_0.5, budget_0.5, budget_1.0 with ZERO writeback contamination!
    """
    rng = np.random.default_rng(seed)
    cfg = Config()
    arms = ('no_hist', 'fixed_2.0', 'fixed_1.0', 'fixed_0.5', 'budget_0.5', 'budget_1.0')
    cells = ('curClean_keyClean', 'curClean_keySwap50', 'curJitter_keyClean', 'curJitter_keySwap50')
    totals = {cell: {a: Counter() for a in arms} for cell in cells}
    max_loss = {cell: {a: 0.0 for a in arms} for cell in cells}

    for sc, tokens in order.items():
        trackers = [Tracker(f'{sc}/{s}', cfg) for s in SIDES]
        ref_hist = HistoryArm('fixed_hist', cfg)  # clean past-only state builder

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

            clean_keys = [tr.update(o, time_us) for tr, o in zip(trackers, obs)]
            swap_keys = [
                maybe_swap_nearby_keys(ks, os_.centers, os_.classes, 0.50, 12.0, rng)
                for ks, os_ in zip(clean_keys, obs)
            ]
            cost_clean, legal = current_graph(*obs)
            dx, dy, dyaw = float(rng.normal(0.0, 1.5)), float(rng.normal(0.0, 1.5)), float(rng.normal(0.0, 6.0))
            a_jit = perturb_aerial_centers(obs[1].centers, dx, dy, dyaw)
            cost_jit = np.linalg.norm(obs[0].centers[:, None, :2] - a_jit[None, :, :2], axis=2) if (len(obs[0].ids) and len(obs[1].ids)) else cost_clean.copy()

            # Snapshot frozen records BEFORE updating ref_hist with current clean frame
            frozen_records = dict(ref_hist.records)
            frozen_last_ts = ref_hist.last_time_us

            for cname, c_mat, k_pair in [
                ('curClean_keyClean', cost_clean, clean_keys),
                ('curClean_keySwap50', cost_clean, swap_keys),
                ('curJitter_keyClean', cost_jit, clean_keys),
                ('curJitter_keySwap50', cost_jit, swap_keys),
            ]:
                x0 = partial_assignment(c_mat, legal, cfg.reject_ground_m, cfg.reject_aerial_m)
                step_map = {'no_hist': Step(x0)}
                for aname, mode, lmax, eta in [
                    ('fixed_2.0', 'fixed_hist', 2.0, 0.5),
                    ('fixed_1.0', 'fixed_hist', 1.0, 0.5),
                    ('fixed_0.5', 'fixed_hist', 0.5, 0.5),
                    ('budget_0.5', 'budget_hist', 2.0, 0.5),
                    ('budget_1.0', 'budget_hist', 2.0, 1.0),
                ]:
                    tmp = HistoryArm(mode, replace(cfg, lambda_max=lmax, eta=eta))
                    tmp.records = dict(frozen_records)
                    tmp.last_time_us = frozen_last_ts
                    step_map[aname] = tmp.step(time_us, c_mat, legal, x0, *k_pair)
                for aname, st in step_map.items():
                    tp, fp, fn = edge_counts(st.pairs, true_edges, n_gt)
                    totals[cname][aname]['tp'] += tp
                    totals[cname][aname]['fp'] += fp
                    totals[cname][aname]['fn'] += fn
                    if st.loss > max_loss[cname][aname]:
                        max_loss[cname][aname] = st.loss

            # Advance clean reference history with clean current frame
            x0_clean = partial_assignment(cost_clean, legal, cfg.reject_ground_m, cfg.reject_aerial_m)
            ref_hist.step(time_us, cost_clean, legal, x0_clean, *clean_keys)

    out = {}
    for cell in cells:
        bf1 = f1_of(totals[cell]['no_hist']['tp'], totals[cell]['no_hist']['fp'], totals[cell]['no_hist']['fn'])
        out[cell] = {}
        for a in arms:
            c = totals[cell][a]
            f1 = f1_of(c['tp'], c['fp'], c['fn'])
            out[cell][a] = {
                'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'],
                'micro_f1': round(f1, 6), 'dF1_pp': round((f1 - bf1) * 100.0, 4),
                'max_loss_m': round(max_loss[cell][a], 4),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()
    order, records, meta, _ = load_inputs(ROOT, None)

    ch3_d1 = run_ch3_equal_card_and_loso(order, records, meta, 'D1_drift_1.8m_6deg', dx=1.5, dy=-1.0, yaw_deg=6.0, epsilon_m=1.5)
    ch3_d2 = run_ch3_equal_card_and_loso(order, records, meta, 'D2_drift_2.5m_10deg', dx=2.0, dy=1.5, yaw_deg=10.0, epsilon_m=1.5)
    ch4_2x2 = run_ch4_2x2_same_snapshot(order, records, meta, seed=42)

    out = {'wall_s': round(time.perf_counter() - t0, 3), 'ch3_controls': [ch3_d1, ch3_d2], 'ch4_2x2_same_snapshot': ch4_2x2}
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'WROTE {args.out} in {out["wall_s"]}s')


if __name__ == '__main__':
    main()
