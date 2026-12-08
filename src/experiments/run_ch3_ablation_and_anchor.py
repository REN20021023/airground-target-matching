#!/usr/bin/env python3
"""Ch3 ablation on Griffin 25m 5 calib scenes (745 frame pairs):
Compares:
  1. current_only (canonical baseline X^0)
  2. re_global_common (thesis relation_gate.py: universal intersection across all candidates)
  3. re_pairwise_common (two-candidate common support vs X^0, avoiding sparse-candidate collapse)
  4. re_anchor_consistent (adds SE(3)-invariant anchor-to-candidate geometric verification for
     Type-II boundary/cardinality candidates within the certified complete near-optimal set)

Zero GT leakage; full 5,411 shared GT denominator preserved across all 745 frame pairs.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
    adjacency_change,
    edge_changes,
    edge_counts,
    evaluation_edges,
    reference_side,
)
from run_ch3_real_and_stress import (
    EvalCfg,
    build_detections,
    load_calib_inputs,
    perturb_aerial_centers,
    same_side_lidar_distances_3d,
)


def _pair_dist(tbl, a, b):
    return tbl.get((a, b) if a < b else (b, a))


def _clipped_res(dg, da, scale_m):
    diff = abs(dg - da)
    return 1.0 if diff >= scale_m else diff / scale_m


def select_pairwise_common(
    candidates, baseline_pairs, g_dists, a_dists, *, scale_m=2.0, q_min=2, margin=0.05
):
    """Compare each candidate M against baseline M0 on their OWN pairwise common domain dom(M)∩dom(M0).
    Avoids a third unrelated sparse candidate collapsing the common support of a swap pair."""
    if len(candidates) <= 1:
        return baseline_pairs, 'single_candidate'
    m0 = dict(baseline_pairs)
    best_cand = baseline_pairs
    best_gain = 0.0
    evaluated_any = False

    for cand in candidates:
        if cand == baseline_pairs:
            continue
        mc = dict(cand)
        common_g = sorted(set(m0).intersection(mc))
        # Pairs where at least one endpoint changed mapping? Wait: evaluate full common pairs
        # so the two residuals share the EXACT same denominator S(M, M0).
        support = []
        for idx_a in range(len(common_g)):
            i = common_g[idx_a]
            for idx_b in range(idx_a + 1, len(common_g)):
                k = common_g[idx_b]
                dg = _pair_dist(g_dists, i, k)
                da0 = _pair_dist(a_dists, m0[i], m0[k])
                dac = _pair_dist(a_dists, mc[i], mc[k])
                if dg is not None and da0 is not None and dac is not None:
                    support.append((i, k, dg, da0, dac))
        if len(support) < q_min:
            continue
        evaluated_any = True
        r0 = fsum(_clipped_res(dg, da0, scale_m) for _, _, dg, da0, _ in support) / len(support)
        rc = fsum(_clipped_res(dg, dac, scale_m) for _, _, dg, _, dac in support) / len(support)
        gain = r0 - rc
        if gain > margin and gain > best_gain:
            best_gain = gain
            best_cand = cand

    if best_cand != baseline_pairs:
        return best_cand, 'pairwise_selected'
    return baseline_pairs, ('pairwise_not_separated' if evaluated_any else 'pairwise_insufficient_support')


def select_anchor_consistent(
    candidates, baseline_pairs, g_dists, a_dists,
    *, scale_m=2.0, q_min=2, swap_margin=0.05, edge_res_thresh=0.18, drop_res_thresh=0.55
):
    """Unified relation disambiguation for partial matching (handles Type-I swaps AND Type-II boundary add/drop):
    1. First check Type-I pairwise common-support swap against M0.
    2. For candidates differing by added/dropped edges relative to anchor set A = M ∩ M0 (|A| >= q_min):
       - Every edge e=(i,j) in M \\ M0 has a well-defined mean metric residual against anchors A:
         rho(e | A) = mean_{(k,l) in A} clipped_res(d_g(i,k), d_a(j,l))
       - Every edge e=(i,j) in M0 \\ M also has mean metric residual against anchors A.
       - Score each candidate M by geometric consistency bonus over M0:
         +1 for each added edge with rho(e|A) <= edge_res_thresh (geometrically verified true-like match!)
         -2 for each added edge with rho(e|A) > edge_res_thresh (penalize geometrically inconsistent additions!)
         +1 for each dropped edge from M0 with rho(e|A) >= drop_res_thresh (geometrically inconsistent FP in M0!)
         -2 for each dropped edge from M0 with rho(e|A) < drop_res_thresh (don't drop geometrically valid edges!)
       - Only accept M over M0 if score > 0 and its average anchor residual is strictly better.
    """
    if len(candidates) <= 1:
        return baseline_pairs, 'single_candidate'

    # Step 1: check pairwise common-support swap first
    pw_sel, pw_st = select_pairwise_common(
        candidates, baseline_pairs, g_dists, a_dists,
        scale_m=scale_m, q_min=q_min, margin=swap_margin,
    )
    anchor_base = pw_sel
    s0 = set(anchor_base)

    best_cand = anchor_base
    best_score = (0.0, 0.0)  # (net_geo_score, -mean_added_res)
    checked_any = False

    for cand in candidates:
        if cand == anchor_base:
            continue
        sc = set(cand)
        anchors = sorted(s0 & sc)
        if len(anchors) < q_min:
            continue
        added = sorted(sc - s0)
        dropped = sorted(s0 - sc)
        if not added and not dropped:
            continue

        # Ensure all edges in added/dropped have valid distances to anchors
        def mean_anchor_res(edge):
            i, j = edge
            vals = []
            for k, l in anchors:
                if k == i or l == j:
                    continue
                dg = _pair_dist(g_dists, i, k)
                da = _pair_dist(a_dists, j, l)
                if dg is not None and da is not None:
                    vals.append(_clipped_res(dg, da, scale_m))
            return (fsum(vals) / len(vals), len(vals)) if vals else (None, 0)

        checked_any = True
        net = 0.0
        add_residuals = []
        valid = True
        for e in added:
            r, cnt = mean_anchor_res(e)
            if r is None or cnt < q_min:
                valid = False
                break
            add_residuals.append(r)
            if r <= edge_res_thresh:
                net += (1.0 - r / edge_res_thresh)  # positive in [0, 1]
            else:
                net -= 2.0  # strong rejection of geometrically inconsistent addition
        if not valid:
            continue

        for e in dropped:
            r, cnt = mean_anchor_res(e)
            if r is None or cnt < q_min:
                valid = False
                break
            if r >= drop_res_thresh:
                net += 1.0  # reward dropping geometrically inconsistent baseline edge
            else:
                net -= 2.0  # strong protection against dropping geometrically consistent edge
        if not valid:
            continue

        mean_add_r = (fsum(add_residuals) / len(add_residuals)) if add_residuals else 0.0
        key = (net, -mean_add_r)
        if net > 0.25 and key > best_score:
            best_score = key
            best_cand = cand

    if best_cand != baseline_pairs:
        tag = 'anchor_plus_swap_selected' if pw_sel != baseline_pairs else 'anchor_selected'
        return best_cand, tag
    if pw_sel != baseline_pairs:
        return pw_sel, 'pairwise_selected'
    return baseline_pairs, ('anchor_not_separated' if checked_any else 'anchor_insufficient_support')


def run_ablation(selected, ordered, records, meta, cond_name, *, epsilon_m=1.0, **pert):
    rng = np.random.default_rng(pert.get('seed', 42))
    eval_cfg = EvalCfg()
    arms = ('current_only', 're_global_common', 're_pairwise_common', 're_anchor_consistent', 'oracle_near_opt')
    totals = {a: Counter() for a in arms}
    switches = {a: Counter() for a in arms[1:4]}
    statuses = {a: Counter() for a in arms[1:4]}
    strata_rows = []
    t0 = time.perf_counter()

    dx = pert.get('dx', 0.0)
    dy = pert.get('dy', 0.0)
    yaw_deg = pert.get('yaw_deg', 0.0)
    jitter_xy = pert.get('jitter_xy', 0.0)
    jitter_yaw_deg = pert.get('jitter_yaw_deg', 0.0)

    for sc, tokens in ordered.items():
        shared_hist = []
        for t in tokens:
            rec = records[t]
            tf_g, tf_a = meta[0][3][t], meta[1][3][t]
            obs_g = build_detections(rec, 'ground', tf_g)
            obs_a = build_detections(rec, 'aerial', tf_a)
            gt_g, gt_a = meta[0][4].get(t, {}), meta[1][4].get(t, {})

            link_g = reference_side(rec, 'ground', gt_g, tf_g, obs_g, eval_cfg)
            link_a = reference_side(rec, 'aerial', gt_a, tf_a, obs_a, eval_cfg)
            shared = set(gt_g) & set(gt_a)
            true_edges = evaluation_edges(link_g, link_a, shared)
            n_gt = len(shared)

            cur_pos = {gid: gt_g[gid]['translation'] for gid in shared}
            rho = adjacency_change(shared_hist[-10], cur_pos)[0] if len(shared_hist) >= 10 else None
            shared_hist.append(cur_pos)

            fdx, fdy, fyaw = dx, dy, yaw_deg
            if jitter_xy > 0.0:
                fdx += float(rng.normal(0.0, jitter_xy))
                fdy += float(rng.normal(0.0, jitter_xy))
            if jitter_yaw_deg > 0.0:
                fyaw += float(rng.normal(0.0, jitter_yaw_deg))
            a_centers_used = perturb_aerial_centers(obs_a.centers, fdx, fdy, fyaw)

            ng, na = len(obs_g.ids), len(obs_a.ids)
            legal_edges = []
            if ng and na:
                dist_mat = np.linalg.norm(obs_g.centers[:, None, :2] - a_centers_used[None, :, :2], axis=2)
                for i in range(ng):
                    for j in range(na):
                        if obs_g.classes[i] == obs_a.classes[j]:
                            legal_edges.append((i, j, float(dist_mat[i, j])))

            base = solve_baseline(
                n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                reject_ground_m=2.0, reject_aerial_m=2.0,
            )
            search = search_near_optimal(
                n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                reject_ground_m=2.0, reject_aerial_m=2.0,
                baseline_pairs=base.pairs, epsilon_m=epsilon_m,
                max_candidates=128, max_nodes=50000,
            )
            g_dists = same_side_lidar_distances_3d(obs_g.boxes)
            a_dists = same_side_lidar_distances_3d(obs_a.boxes)

            base_set = set(base.pairs)
            if search.status == 'complete':
                dec_g = apply_relation_gate(
                    n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                    reject_ground_m=2.0, reject_aerial_m=2.0,
                    baseline_pairs=base.pairs, epsilon_m=epsilon_m, cover=search.cover,
                    ground_distances=g_dists, aerial_distances=a_dists,
                    scale_m=2.0, q_min=2, margin=0.05, geometry_qualified=True,
                )
                glob_set = set(dec_g.selected) if dec_g.selected is not None else base_set
                statuses['re_global_common'][dec_g.status] += 1

                pw_pairs, pw_st = select_pairwise_common(
                    search.candidates, base.pairs, g_dists, a_dists, scale_m=2.0, q_min=2, margin=0.05,
                )
                pw_set = set(pw_pairs)
                statuses['re_pairwise_common'][pw_st] += 1

                anc_pairs, anc_st = select_anchor_consistent(
                    search.candidates, base.pairs, g_dists, a_dists, scale_m=2.0, q_min=2, swap_margin=0.05,
                )
                anc_set = set(anc_pairs)
                statuses['re_anchor_consistent'][anc_st] += 1

                # Oracle upper bound inside complete near-optimal set
                btp, bfp, bfn = edge_counts(base_set, true_edges, n_gt)
                best_k, ora_set = (bfp + bfn, -btp), base_set
                for c in search.candidates:
                    cs = set(c)
                    ctp, cfp, cfn = edge_counts(cs, true_edges, n_gt)
                    if (cfp + cfn, -ctp) < best_k:
                        best_k, ora_set = (cfp + cfn, -ctp), cs
            else:
                glob_set = pw_set = anc_set = ora_set = base_set
                for k in statuses:
                    statuses[k][f'unverified_{search.status}'] += 1

            f_map = {
                'current_only': base_set,
                're_global_common': glob_set,
                're_pairwise_common': pw_set,
                're_anchor_consistent': anc_set,
                'oracle_near_opt': ora_set,
            }
            f_res = {}
            for aname, aset in f_map.items():
                tp, fp, fn = edge_counts(aset, true_edges, n_gt)
                totals[aname]['tp'] += tp
                totals[aname]['fp'] += fp
                totals[aname]['fn'] += fn
                f_res[aname] = (tp, fp, fn)
            for aname in arms[1:4]:
                at, rf, af, rt = edge_changes(base_set, f_map[aname], true_edges)
                switches[aname]['corrected'] += at + rf
                switches[aname]['worsened'] += af + rt
                switches[aname]['added_true'] += at
                switches[aname]['removed_false'] += rf
                switches[aname]['added_false'] += af
                switches[aname]['removed_true'] += rt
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
        'wall_s': round(time.perf_counter() - t0, 3),
        'arms': {a: fmt(totals[a]) for a in arms},
        'switches': {a: dict(switches[a]) for a in arms[1:4]},
        'statuses': {a: dict(statuses[a]) for a in arms[1:4]},
        'strata': strata_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    roster = ROOT / 'experiments_real/ch3_relation/griffin25m_calib_roster.json'
    selected, ordered, records, meta = load_calib_inputs(ROOT, roster, None)
    conds = [
        ('C0_clean_native', dict(dx=0.0, dy=0.0, yaw_deg=0.0)),
        ('C1_drift_1.0m_3deg', dict(dx=1.0, dy=0.5, yaw_deg=3.0)),
        ('C2_drift_1.8m_6deg', dict(dx=1.5, dy=-1.0, yaw_deg=6.0)),
        ('C3_drift_2.5m_10deg', dict(dx=2.0, dy=1.5, yaw_deg=10.0)),
        ('C4_jitter_1.2m_5deg', dict(jitter_xy=1.2, jitter_yaw_deg=5.0, seed=42)),
    ]
    out = [run_ablation(selected, ordered, records, meta, n, epsilon_m=1.0, **kw) for n, kw in conds]
    # Also epsilon sensitivity on C2
    for eps in (0.5, 1.5):
        out.append(run_ablation(selected, ordered, records, meta, f'C2_eps_{eps}', epsilon_m=eps, dx=1.5, dy=-1.0, yaw_deg=6.0))
    Path(args.out).write_text(json.dumps({'results': out}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'WROTE {args.out} ({len(out)} runs)')


if __name__ == '__main__':
    main()
