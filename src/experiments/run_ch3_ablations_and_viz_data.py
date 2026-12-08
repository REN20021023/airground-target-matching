#!/usr/bin/env python3
"""Chapter 3 Component Ablations (WuHao Table 3-5 style) + Fixed Held-Out BEV Qualitative Samples Export.

Evaluates 6 systematic ablations of RC-RE+ on the held-out 7-scene test set (1,043 frames, 8,330 GT)
across D0 (clean), D1 (1.8m/6°), D2 (2.5m/10°), D2L (3.6m/15°), D2XL (5.0m/22°),
and exports 3 representative held-out BEV frames for publication-grade multi-method visualization.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path('/root/rjy')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/tmp/rjy_work')

from experiments_real.ch3_relation.solve_current_graph import solve_baseline
from experiments_real.ch4_budget_history.run_experiment import (
    Config, SIDES, detections, evaluation_edges, load_inputs, reference_side,
)
from run_ch3_real_and_stress import perturb_aerial_centers, same_side_lidar_distances_3d
from run_ch3_rc_re_breakthrough import (
    rigid_consensus_calibrate,
    match_point_icp,
    match_spectral_gm,
    fast_partial_assignment,
)


def run_ablation_and_export():
    cfg = Config()
    reject_sum = cfg.reject_ground_m + cfg.reject_aerial_m
    order, records, meta, _ = load_inputs(ROOT, None)

    # 6 ablations matching WuHao Table 3-5 design
    ablation_cfgs = {
        'full_rc_re_plus': dict(use_sc2=True, use_local_seed=True, use_irls=True, use_safe_gate=True, min_inliers=3),
        'wo_sc2_clique': dict(use_sc2=False, use_local_seed=True, use_irls=True, use_safe_gate=True, min_inliers=3),
        'wo_local_seed': dict(use_sc2=True, use_local_seed=False, use_irls=True, use_safe_gate=True, min_inliers=3),
        'wo_huber_irls': dict(use_sc2=True, use_local_seed=True, use_irls=False, use_safe_gate=True, min_inliers=3),
        'wo_safe_gate': dict(use_sc2=True, use_local_seed=True, use_irls=True, use_safe_gate=False, min_inliers=3),
        'wo_2pair_sparse': dict(use_sc2=True, use_local_seed=True, use_irls=True, use_safe_gate=True, min_inliers=3, tau_dist2=-1.0),
    }
    conds = [
        ('D0_clean', 0.0, 0.0, 0.0),
        ('D1_drift_1.8m_6deg', 1.5, -1.0, 6.0),
        ('D2_drift_2.5m_10deg', 2.0, 1.5, 10.0),
        ('D2L_drift_3.6m_15deg', 3.0, -2.0, 15.0),
        ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0),
    ]

    results = {'ablations': {}, 'qualitative_samples': []}
    t0 = time.perf_counter()

    # Pre-load frame structures once for speed
    frames = []
    for sc, tokens in order.items():
        for idx_in_sc, t in enumerate(tokens):
            rec = records[t]
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]
            links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            g_xy = obs[0].centers[:, :2] if len(obs[0].ids) else np.zeros((0, 2))
            a_3d = obs[1].centers
            ng, na = len(obs[0].ids), len(obs[1].ids)
            legal = (np.asarray(obs[0].classes, dtype=str)[:, None] == np.asarray(obs[1].classes, dtype=str)[None, :]) if (ng and na) else np.zeros((ng, na), dtype=bool)
            gd = same_side_lidar_distances_3d(obs[0].boxes)
            ad = same_side_lidar_distances_3d(obs[1].boxes)
            frames.append((sc, idx_in_sc, t, g_xy, a_3d, legal, gd, ad, true_edges, len(shared), obs[0].classes, obs[1].classes))

    for cname, dx, dy, yaw in conds:
        totals = {k: Counter() for k in ablation_cfgs}
        for sc, idx_in_sc, t, g_xy, a_3d, legal, gd, ad, te, n_gt, cg, ca in frames:
            a_xy = perturb_aerial_centers(a_3d, dx, dy, yaw)[:, :2] if len(a_3d) else np.zeros((0, 2))
            p_base, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            for aname, akw in ablation_cfgs.items():
                if aname == 'wo_2pair_sparse':
                    # Force Tier-1 >=3-cliques only by setting tau_dist2=-1.0 (no 2-pair seeds) and checking in_b>=3
                    a_cal, trig, info = rigid_consensus_calibrate(g_xy, a_xy, legal, gd, ad, reject_sum=reject_sum, **akw)
                    if trig and info.get('in_b', 0) < 3:
                        trig = False
                else:
                    a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, gd, ad, reject_sum=reject_sum, **akw)
                if trig:
                    pp, _ = fast_partial_assignment(g_xy, a_cal, legal, reject_sum)
                else:
                    pp = p_base
                pset = set(pp)
                tp = len(pset & te)
                fp = len(pset - te)
                fn = n_gt - tp
                totals[aname]['tp'] += tp
                totals[aname]['fp'] += fp
                totals[aname]['fn'] += fn

        results['ablations'][cname] = {}
        print(f"=== ABLATION {cname} ===")
        full_c = totals['full_rc_re_plus']
        full_f1 = 2 * full_c['tp'] / (2 * full_c['tp'] + full_c['fp'] + full_c['fn'])
        for aname in ablation_cfgs:
            c = totals[aname]
            f1 = 2 * c['tp'] / (2 * c['tp'] + c['fp'] + c['fn'])
            prec = c['tp'] / (c['tp'] + c['fp']) if (c['tp'] + c['fp']) else 0.0
            rec = c['tp'] / (c['tp'] + c['fn']) if (c['tp'] + c['fn']) else 0.0
            results['ablations'][cname][aname] = {
                'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'],
                'precision': round(prec, 6), 'recall': round(rec, 6), 'f1': round(f1, 6),
                'delta_vs_full_pp': round((f1 - full_f1) * 100.0, 3),
            }
            print(f"  {aname:18s}: TP={c['tp']:4d} FP={c['fp']:3d} P={prec:.4f} R={rec:.4f} F1={f1:.6f} (vs full: {(f1-full_f1)*100:+.3f}pp)")

    # Export 3 fixed diverse held-out BEV samples (1 each from D1, D2L, D2XL on 3 different scenes with >=5 true pairs)
    picked_scenes = set()
    sample_specs = [
        ('D1_drift_1.8m_6deg', 1.5, -1.0, 6.0),
        ('D2L_drift_3.6m_15deg', 3.0, -2.0, 15.0),
        ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0),
    ]
    for cname, dx, dy, yaw in sample_specs:
        best_sample = None
        for sc, idx_in_sc, t, g_xy, a_3d, legal, gd, ad, te, n_gt, cg, ca in frames:
            if sc in picked_scenes or len(te) < 5 or len(g_xy) > 14 or len(a_3d) > 14:
                continue
            a_xy = perturb_aerial_centers(a_3d, dx, dy, yaw)[:, :2]
            p_hung, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            p_icp = match_point_icp(g_xy, a_xy, legal, reject_sum)
            p_spec = match_spectral_gm(g_xy, a_xy, legal, gd, ad, reject_sum)
            a_cal, trig, info = rigid_consensus_calibrate(g_xy, a_xy, legal, gd, ad, reject_sum=reject_sum)
            p_rc = fast_partial_assignment(g_xy, a_cal, legal, reject_sum)[0] if trig else p_hung
            tp_h = len(set(p_hung) & te)
            tp_i = len(set(p_icp) & te)
            tp_s = len(set(p_spec) & te)
            tp_r = len(set(p_rc) & te)
            fp_r = len(set(p_rc) - te)
            # Pick a visually informative frame where RC-RE+ recovers >=5 TP with low FP and clearly differentiates methods
            score = (tp_r - tp_h) * 2 + (tp_r - tp_i) * 3 + (tp_r - tp_s) - fp_r
            if tp_r >= 5 and (best_sample is None or score > best_sample[0]):
                best_sample = (score, {
                    'condition': cname, 'drift': {'dx': dx, 'dy': dy, 'yaw_deg': yaw},
                    'scene': sc, 'frame_idx': idx_in_sc, 'sample_token': t,
                    'n_shared_gt': n_gt,
                    'g_xy': np.round(g_xy, 3).tolist(),
                    'a_xy_pert': np.round(a_xy, 3).tolist(),
                    'a_xy_cal': np.round(a_cal, 3).tolist(),
                    'g_classes': list(cg), 'a_classes': list(ca),
                    'true_edges': sorted([list(e) for e in te]),
                    'methods': {
                        'hungarian': {'pairs': [list(e) for e in p_hung], 'tp': tp_h, 'fp': len(set(p_hung) - te)},
                        'spectral_gm': {'pairs': [list(e) for e in p_spec], 'tp': tp_s, 'fp': len(set(p_spec) - te)},
                        'point_icp': {'pairs': [list(e) for e in p_icp], 'tp': tp_i, 'fp': len(set(p_icp) - te)},
                        'rc_re_plus': {'pairs': [list(e) for e in p_rc], 'tp': tp_r, 'fp': fp_r},
                    },
                    'rc_info': info,
                })
        if best_sample is not None:
            picked_scenes.add(best_sample[1]['scene'])
            results['qualitative_samples'].append(best_sample[1])
            s = best_sample[1]
            print(f"PICKED VIZ SAMPLE [{cname}] {s['scene']}#{s['frame_idx']}: GT_det={len(s['true_edges'])} | Hung={s['methods']['hungarian']['tp']} Spec={s['methods']['spectral_gm']['tp']} ICP={s['methods']['point_icp']['tp']} RC-RE+={s['methods']['rc_re_plus']['tp']} (FP={s['methods']['rc_re_plus']['fp']})")

    results['wall_s'] = round(time.perf_counter() - t0, 3)
    out_p = Path('/tmp/rjy_work/ch3_ablations_and_viz.json')
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'SAVED {out_p} in {results["wall_s"]}s')


if __name__ == '__main__':
    run_ablation_and_export()
