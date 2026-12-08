#!/usr/bin/env python3
"""v5.1 Dataset C: Real-World Vehicle-to-UAV Benchmark on V2U4Real (CVPR 2026, Xiamen Univ.)
Official Labeled Validation Split — ALL 9 Real-World Scenes (2,474 Synchronized Vehicle+UAV Frames).

Zero-Shot Cross-Domain Generalization (ALL hyperparameters strictly frozen from Griffin-25m DEV 5 scenes!):
  - ZERO synthetic observation noise added: uses genuine independent real-world Vehicle LiDAR & UAV LiDAR
    3D box annotations (median native cross-view center discrepancy 0.3578 m, mean 0.4401 m, asymmetric visibility).
  - Ground-truth physical correspondences for EVALUATION ONLY are built in the official calibrated V2U4Real
    world frame via strict same-class one-to-one matching (<= 2.0 m), verified against raw cross-agent IDs
    (83.83% raw cross-agent ID agreement), and NEVER leaked to any matcher.
  - Runs BOTH:
      1) Ch 3 Single-Frame 10-Method Frontier Comparison (D0..D4 up to 8.0m/32 deg) + 8-Arm Ablation
      2) Ch 4 Sequential 13-Method Standalone + 10-Method Same-Frontend (RC + X) Fair Showdown
         with Proxy Cross-View Association Switch Count (CV-Switch-Proxy), Loss-Budget Audit, and Over-Budget Frames!
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from math import cos, sin
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path('/root/rjy')
for p in (str(ROOT), '/tmp/rjy_work'):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments_real.ch4_budget_history.run_experiment import Config, HistoryArm, Tracker
from run_ch3_real_and_stress import perturb_aerial_centers, same_side_lidar_distances_3d
from run_ch3_rc_re_breakthrough import (
    fast_partial_assignment, match_point_icp, match_spectral_gm,
    rigid_consensus_calibrate,
)
from run_ch3_v4_frontier_suite import (
    match_gnc_tls, match_mac_clique, match_ransac_2pt, match_rrwm_gm,
    rigid_consensus_disentangled,
)
from run_ch4_st_synergy_suite import GreedyTrackLinkArm, SimpleEMAArm, inject_local_id_swaps
from run_ch4_v4_breakthrough_suite import CausalPoseMemory
from run_griffin40m_ch4_multibaseline_suite import (
    ByteTrackTwoStageArm, CoAlignPoseSmoothArm, KalmanSortCrossViewArm,
    OCSortCrossViewArm, SimpleObsWrapper,
)
from run_v5_ch3_ch4_calibrated_showdown import (
    eval_same_frontend_stream, match_ransac_2pt_safegate, summarize_sf,
)

V2U_ROOT = Path('/tmp/v2u4real_yaml/val_clean')


def x_to_world(pose: list[float]) -> np.ndarray:
    x, y, z, roll, yaw, pitch = [float(v) for v in pose[:6]]
    R = Rotation.from_euler('ZYX', [yaw, pitch, roll], degrees=True).as_matrix()
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = [x, y, z]
    return M


def norm_cls(c: str | None) -> str:
    s = str(c or 'car').strip().lower()
    if 'car' in s or 'truck' in s or 'bus' in s or 'van' in s:
        return 'car'
    if 'cyc' in s or 'bic' in s or 'moto' in s:
        return 'bicycle'
    if 'ped' in s:
        return 'pedestrian'
    return s


def match_sinkhorn_ot(g_xy, a_xy, legal, reject_sum=4.0, reg=0.4, n_iter=30):
    ng, na = len(g_xy), len(a_xy)
    if ng == 0 or na == 0:
        return set()
    dist = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
    C = np.full((ng + 1, na + 1), reject_sum, dtype=np.float64)
    C[:ng, :na] = np.where(legal, dist, 50.0)
    C[ng, na] = 0.0
    K = np.exp(-C / reg)
    r = np.ones(ng + 1); r[-1] = na
    c = np.ones(na + 1); c[-1] = ng
    u = np.ones(ng + 1); v = np.ones(na + 1)
    for _ in range(n_iter):
        u = r / np.maximum(K @ v, 1e-12)
        v = c / np.maximum(K.T @ u, 1e-12)
    P = (u[:, None] * K) * v[None, :]
    # Greedy one-to-one decoding above dustbin
    pairs = set()
    used_g, used_a = set(), set()
    cands = [(P[i, j], i, j) for i in range(ng) for j in range(na)
             if legal[i, j] and dist[i, j] < reject_sum and P[i, j] > max(P[i, na], P[ng, j])]
    cands.sort(reverse=True)
    for _, i, j in cands:
        if i not in used_g and j not in used_a:
            pairs.add((i, j)); used_g.add(i); used_a.add(j)
    return pairs


def load_v2u4real_val() -> tuple[dict[str, list[dict]], dict]:
    """Load ALL 9 official labeled V2U4Real/val scenes with genuine real-world Vehicle & UAV LiDAR boxes."""
    cfg = Config()
    frames_by_scene = {}
    tot_frames = tot_g = tot_a = tot_gt = 0
    matched_dists = []
    same_id_hits = 0
    per_scene_stats = {}

    for sc_dir in sorted(V2U_ROOT.iterdir()):
        if not sc_dir.is_dir():
            continue
        d1 = sc_dir / 'agent-1'
        d2 = sc_dir / 'agent-2'
        if not d1.exists() or not d2.exists():
            continue
        f1 = {p.name: p for p in sorted(d1.glob('*.yaml'))}
        f2 = {p.name: p for p in sorted(d2.glob('*.yaml'))}
        common = sorted(set(f1) & set(f2))
        if not common:
            continue

        tr_g = Tracker(f'{sc_dir.name}/ground', cfg)
        tr_a = Tracker(f'{sc_dir.name}/aerial', cfg)
        flist = []
        sc_gt = sc_g = sc_a = 0
        for fn in common:
            ts_sec = float(fn.removesuffix('.yaml'))
            time_us = int(round(ts_sec * 1e6))
            y1 = yaml.safe_load(f1[fn].read_text(encoding='utf-8'))
            y2 = yaml.safe_load(f2[fn].read_text(encoding='utf-8'))
            M1 = x_to_world(y1['lidar_pose'])
            M2 = x_to_world(y2['lidar_pose'])
            v1 = y1.get('vehicles') or {}
            v2 = y2.get('vehicles') or {}

            g_pts, g_cls, g_raw_ids = [], [], []
            for k, v in sorted(v1.items()):
                loc = np.asarray(v['location'], dtype=np.float64)
                w = (M1 @ np.append(loc, 1.0))[:3]
                g_pts.append(w); g_cls.append(norm_cls(v.get('obj_type'))); g_raw_ids.append(str(k))

            a_pts, a_cls, a_raw_ids = [], [], []
            for k, v in sorted(v2.items()):
                loc = np.asarray(v['location'], dtype=np.float64)
                w = (M2 @ np.append(loc, 1.0))[:3]
                a_pts.append(w); a_cls.append(norm_cls(v.get('obj_type'))); a_raw_ids.append(str(k))

            g_arr = np.asarray(g_pts, dtype=np.float64) if g_pts else np.zeros((0, 3), dtype=np.float64)
            a_arr = np.asarray(a_pts, dtype=np.float64) if a_pts else np.zeros((0, 3), dtype=np.float64)
            g_cls_t, a_cls_t = tuple(g_cls), tuple(a_cls)

            # Evaluation GT physical correspondence in official calibrated world frame (<= 2.0m, same class)
            true_edges = set()
            g_true_inst = {i: f'{sc_dir.name}_g_{gid}' for i, gid in enumerate(g_raw_ids)}
            a_true_inst = {j: f'{sc_dir.name}_a_{aid}' for j, aid in enumerate(a_raw_ids)}
            if len(g_arr) and len(a_arr):
                dmat = np.linalg.norm(g_arr[:, None, :2] - a_arr[None, :, :2], axis=2)
                legal_gt = np.asarray(g_cls_t)[:, None] == np.asarray(a_cls_t)[None, :]
                big = np.where(legal_gt & (dmat <= 2.0), dmat, 1e6)
                ri, ci = linear_sum_assignment(big)
                for r, c in zip(ri, ci):
                    if big[r, c] <= 2.0:
                        true_edges.add((int(r), int(c)))
                        matched_dists.append(float(big[r, c]))
                        # Assign unified physical instance ID for CV-IDSW evaluation only
                        a_true_inst[int(c)] = g_true_inst[int(r)]
                        if g_raw_ids[int(r)] == a_raw_ids[int(c)]:
                            same_id_hits += 1

            og = SimpleObsWrapper(g_arr, g_cls_t)
            oa = SimpleObsWrapper(a_arr, a_cls_t)
            kg = tr_g.update(og, time_us)
            ka = tr_a.update(oa, time_us)

            flist.append({
                'time_us': time_us,
                'g_centers': g_arr, 'a_centers': a_arr,
                'g_classes': g_cls_t, 'a_classes': a_cls_t,
                'g_keys': kg, 'a_keys': ka,
                'true_edges': true_edges, 'n_gt': len(true_edges),
                'g_true_inst': g_true_inst, 'a_true_inst': a_true_inst,
            })
            sc_gt += len(true_edges); sc_g += len(g_arr); sc_a += len(a_arr)

        frames_by_scene[sc_dir.name] = flist
        per_scene_stats[sc_dir.name] = {'frames': len(flist), 'shared_gt': sc_gt, 'mean_g': round(sc_g/len(flist), 2), 'mean_a': round(sc_a/len(flist), 2)}
        tot_frames += len(flist); tot_gt += sc_gt; tot_g += sc_g; tot_a += sc_a

    stats = {
        'dataset': 'V2U4Real (CVPR 2026) Official Labeled Validation Split (Real-World Vehicle + UAV Ouster LiDAR)',
        'n_scenes': len(frames_by_scene),
        'n_frames': tot_frames,
        'total_shared_gt': tot_gt,
        'mean_shared_gt_per_frame': round(tot_gt / max(1, tot_frames), 2),
        'mean_ground_objs_per_frame': round(tot_g / max(1, tot_frames), 2),
        'mean_uav_objs_per_frame': round(tot_a / max(1, tot_frames), 2),
        'native_world_center_diff_median_m': round(float(np.median(matched_dists)), 4) if matched_dists else 0.0,
        'native_world_center_diff_mean_m': round(float(np.mean(matched_dists)), 4) if matched_dists else 0.0,
        'native_world_center_diff_p95_m': round(float(np.percentile(matched_dists, 95)), 4) if matched_dists else 0.0,
        'raw_cross_agent_id_agreement_pct': round(same_id_hits / max(1, tot_gt) * 100.0, 2),
        'per_scene': per_scene_stats,
    }
    return frames_by_scene, stats


def run_ch3_v2u4real(frames_by_scene: dict[str, list[dict]]) -> tuple[dict, dict]:
    reject_sum = 4.0
    tiers = [
        ('D0_clean', 0.0, 0.0, 0.0),
        ('D1_drift_1.8m_6deg', 1.44, 1.08, 6.0),
        ('D2_drift_2.5m_10deg', 2.0, 1.5, 10.0),
        ('D2L_drift_3.6m_15deg', 2.88, 2.16, 15.0),
        ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0),
        ('D3_drift_6.5m_28deg', 5.2, 3.9, 28.0),
        ('D4_drift_8.0m_32deg', 6.4, 4.8, 32.0),
    ]
    methods = (
        'hungarian', 'sinkhorn_ot', 'spectral_gm', 'rrwm_gm', 'point_icp',
        'gnc_tls', 'mac_clique', 'ransac_2pt', 'ransac_2pt_safegate', 'rc_only',
    )
    main_res = {}
    for tk, dx, dy, yaw in tiers:
        tot = {m: Counter() for m in methods}
        per_sc = {sc: {m: Counter() for m in methods} for sc in frames_by_scene}
        t_acc = {m: 0.0 for m in methods}
        n_f = 0
        for sc, flist in frames_by_scene.items():
            for fr in flist:
                n_f += 1
                g_xy = fr['g_centers'][:, :2] if len(fr['g_centers']) else np.zeros((0, 2))
                a_p = perturb_aerial_centers(fr['a_centers'], dx, dy, yaw) if len(fr['a_centers']) else np.zeros((0, 3))
                a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
                ng, na = len(g_xy), len(a_xy)
                legal = (
                    np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :]
                    if (ng and na) else np.zeros((ng, na), dtype=bool)
                )
                true_edges = fr['true_edges']
                n_gt = fr['n_gt']

                outs = {}
                t0 = time.perf_counter()
                p_h, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
                outs['hungarian'] = set(p_h); t_acc['hungarian'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                outs['sinkhorn_ot'] = match_sinkhorn_ot(g_xy, a_xy, legal, reject_sum)
                t_acc['sinkhorn_ot'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                gc3 = fr['g_centers']
                gd3 = {(i, k): float(np.linalg.norm(gc3[i] - gc3[k])) for i in range(len(gc3)) for k in range(i + 1, len(gc3))}
                ad3 = {(j, l): float(np.linalg.norm(a_p[j] - a_p[l])) for j in range(len(a_p)) for l in range(j + 1, len(a_p))}
                outs['spectral_gm'] = set(match_spectral_gm(g_xy, a_xy, legal, gd3, ad3, reject_sum=reject_sum))
                t_acc['spectral_gm'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                outs['rrwm_gm'] = set(match_rrwm_gm(g_xy, a_xy, legal, reject_sum=reject_sum))
                t_acc['rrwm_gm'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                outs['point_icp'] = set(match_point_icp(g_xy, a_xy, legal, reject_sum=reject_sum))
                t_acc['point_icp'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                outs['gnc_tls'] = set(match_gnc_tls(g_xy, a_xy, legal, reject_sum=reject_sum))
                t_acc['gnc_tls'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                outs['mac_clique'] = set(match_mac_clique(g_xy, a_xy, legal, reject_sum=reject_sum))
                t_acc['mac_clique'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                outs['ransac_2pt'] = set(match_ransac_2pt(g_xy, a_xy, legal, reject_sum=reject_sum))
                t_acc['ransac_2pt'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                outs['ransac_2pt_safegate'] = match_ransac_2pt_safegate(g_xy, a_xy, legal, reject_sum=reject_sum)
                t_acc['ransac_2pt_safegate'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
                p_rc, _ = fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, reject_sum)
                outs['rc_only'] = set(p_rc); t_acc['rc_only'] += time.perf_counter() - t0

                for m, ps in outs.items():
                    tp = len(ps & true_edges)
                    tot[m]['tp'] += tp; tot[m]['fp'] += len(ps - true_edges); tot[m]['fn'] += n_gt - tp
                    per_sc[sc][m]['tp'] += tp; per_sc[sc][m]['fp'] += len(ps - true_edges); per_sc[sc][m]['fn'] += n_gt - tp

        def f1_of(c):
            d = 2 * c['tp'] + c['fp'] + c['fn']
            return 2 * c['tp'] / d if d else 0.0

        row = {}
        for m in methods:
            c = tot[m]
            p = c['tp'] / (c['tp'] + c['fp']) if (c['tp'] + c['fp']) else 0.0
            r = c['tp'] / (c['tp'] + c['fn']) if (c['tp'] + c['fn']) else 0.0
            row[m] = {'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'], 'precision': round(p, 6), 'recall': round(r, 6), 'f1': round(f1_of(c), 6), 'ms_per_frame': round(t_acc[m] * 1000.0 / n_f, 3)}
        loso_vs_h = [round((f1_of(tot['rc_only'] - per_sc[sc]['rc_only']) - f1_of(tot['hungarian'] - per_sc[sc]['hungarian'])) * 100.0, 2) for sc in sorted(frames_by_scene)]
        row['_loso_rc_vs_hungarian_pp'] = loso_vs_h
        main_res[tk] = row
        print(f"[V2U-CH3 {tk:21s}] Hung={row['hungarian']['f1']*100:5.2f} | GNC={row['gnc_tls']['f1']*100:5.2f} | ICP={row['point_icp']['f1']*100:5.2f} | "
              f"MAC={row['mac_clique']['f1']*100:5.2f} | RRWM={row['rrwm_gm']['f1']*100:5.2f} | RAN={row['ransac_2pt']['f1']*100:5.2f} | "
              f"RAN+G={row['ransac_2pt_safegate']['f1']*100:5.2f} | RC={row['rc_only']['f1']*100:5.2f}(P={row['rc_only']['precision']*100:5.2f},{row['rc_only']['ms_per_frame']}ms)", flush=True)

    # 8-arm component switch ablation on V2U4Real (D0 & D2XL)
    ab_arms = [
        ('full_rc', dict()),
        ('wo_sc2_only', dict(use_sc2_clique=False)),
        ('wo_2pair_only', dict(use_2pair_seed=False)),
        ('wo_2inlier_gate_only', dict(use_2inlier_gate=False)),
        ('wo_global_compat_both', dict(use_sc2_clique=False, use_2pair_seed=False)),
        ('wo_local_seed', dict(use_local_seed=False)),
        ('wo_cauchy_irls', dict(use_irls=False)),
        ('wo_safe_gate', dict(use_safe_gate=False)),
    ]
    ab_res = {}
    for tk, dx, dy, yaw in [('D0_clean', 0.0, 0.0, 0.0), ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0)]:
        ab_res[tk] = {}
        base_f1 = None
        for aname, akw in ab_arms:
            c = Counter()
            for sc, flist in frames_by_scene.items():
                for fr in flist:
                    g_xy = fr['g_centers'][:, :2] if len(fr['g_centers']) else np.zeros((0, 2))
                    a_p = perturb_aerial_centers(fr['a_centers'], dx, dy, yaw) if len(fr['a_centers']) else np.zeros((0, 3))
                    a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
                    ng, na = len(g_xy), len(a_xy)
                    legal = (
                        np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :]
                        if (ng and na) else np.zeros((ng, na), dtype=bool)
                    )
                    a_cal, trig = rigid_consensus_disentangled(g_xy, a_xy, legal, reject_sum=reject_sum, **akw)
                    p, _ = fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, reject_sum)
                    ps = set(p)
                    tp = len(ps & fr['true_edges'])
                    c['tp'] += tp; c['fp'] += len(ps - fr['true_edges']); c['fn'] += fr['n_gt'] - tp
            f1 = 2 * c['tp'] / (2 * c['tp'] + c['fp'] + c['fn']) if (2 * c['tp'] + c['fp'] + c['fn']) else 0.0
            if base_f1 is None:
                base_f1 = f1
            ab_res[tk][aname] = {'f1': round(f1, 6), 'delta_pp': round((f1 - base_f1) * 100.0, 2), 'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn']}
        print(f"[V2U-ABL {tk}] " + ' | '.join(f"{k}:{v['f1']*100:.2f}({v['delta_pp']:+.2f})" for k, v in ab_res[tk].items()), flush=True)
    return main_res, ab_res


def eval_standalone_v2u(frames_by_scene, *, dx=0.0, dy=0.0, yaw_deg=0.0, jitter_xy=0.0, jitter_yaw=0.0, idswap_prob=0.0, abrupt_switch=False, seed=42):
    rng = np.random.default_rng(seed)
    cfg = Config()
    reject_sum = 4.0
    methods = ('no_hist', 'greedy_track_link', 'ema_soft_hist', 'kalman_sort', 'ocsort_track', 'bytetrack_2stage', 'coalign_posesmooth', 'fixed_2.0', 'budget_0.5', 'budget_1.0', 'rc_only', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0')
    tot = {m: Counter() for m in methods}
    max_loss = {m: 0.0 for m in ('fixed_2.0', 'budget_0.5', 'budget_1.0', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0')}
    over_eta = {m: 0 for m in ('budget_0.5', 'budget_1.0', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0')}

    for sc, flist in frames_by_scene.items():
        arm_gtl = GreedyTrackLinkArm(); arm_ema = SimpleEMAArm()
        arm_sort = KalmanSortCrossViewArm(); arm_oc = OCSortCrossViewArm()
        arm_byte = ByteTrackTwoStageArm(); arm_ca = CoAlignPoseSmoothArm()
        arm_f2 = HistoryArm('fixed_hist', replace(cfg, lambda_max=2.0))
        arm_b05 = HistoryArm('budget_hist', replace(cfg, eta=0.5))
        arm_b1 = HistoryArm('budget_hist', replace(cfg, eta=1.0))
        arm_st = HistoryArm('budget_hist', replace(cfg, eta=1.0))
        arm_stp = HistoryArm('budget_hist', replace(cfg, eta=1.0))
        pose_mem = CausalPoseMemory()
        n_tok = len(flist)

        for idx, fr in enumerate(flist):
            time_us = fr['time_us']
            g_c, a_c = fr['g_centers'], fr['a_centers']
            g_cls, a_cls = fr['g_classes'], fr['a_classes']
            keys = (
                inject_local_id_swaps(fr['g_keys'], g_c, g_cls, idswap_prob, rng),
                inject_local_id_swaps(fr['a_keys'], a_c, a_cls, idswap_prob, rng),
            ) if idswap_prob > 0.0 else (fr['g_keys'], fr['a_keys'])

            if abrupt_switch:
                if idx < n_tok // 3:
                    fdx, fdy, fyaw = 4.0, 3.0, 22.0
                elif idx < 2 * n_tok // 3:
                    fdx, fdy, fyaw = 0.0, 0.0, 0.0
                else:
                    fdx, fdy, fyaw = -3.0, 2.5, -15.0
            else:
                fdx, fdy, fyaw = dx, dy, yaw_deg
            if jitter_xy > 0.0:
                fdx += float(rng.normal(0.0, jitter_xy)); fdy += float(rng.normal(0.0, jitter_xy))
            if jitter_yaw > 0.0:
                fyaw += float(rng.normal(0.0, jitter_yaw))

            g_xy = g_c[:, :2] if len(g_c) else np.zeros((0, 2))
            a_p = perturb_aerial_centers(a_c, fdx, fdy, fyaw) if len(a_c) else np.zeros((0, 3))
            a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
            ng, na = len(g_xy), len(a_xy)
            legal = np.asarray(g_cls, dtype=str)[:, None] == np.asarray(a_cls, dtype=str)[None, :] if (ng and na) else np.zeros((ng, na), dtype=bool)
            cost = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))
            p0, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            bset = set(p0)

            s_gtl = arm_gtl.step(cost, legal, keys[0], keys[1], reject_sum)
            s_ema = arm_ema.step(cost, legal, keys[0], keys[1], reject_sum)
            if isinstance(s_ema, tuple):
                s_ema = s_ema[0]
            s_sort = arm_sort.step(time_us, g_xy, a_xy, cost, legal, keys[0], keys[1], reject_sum)
            s_oc = arm_oc.step(time_us, g_xy, a_xy, cost, legal, keys[0], keys[1], reject_sum)
            s_byte = arm_byte.step(time_us, cost, legal, keys[0], keys[1], reject_sum)
            s_ca = arm_ca.step(g_xy, a_xy, legal, reject_sum)
            r_f2 = arm_f2.step(time_us, cost, legal, bset, *keys)
            r_b05 = arm_b05.step(time_us, cost, legal, bset, *keys)
            r_b1 = arm_b1.step(time_us, cost, legal, bset, *keys)

            a_cal, trig, rc_info = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
            cost_rc = np.linalg.norm(g_xy[:, None, :] - a_cal[None, :, :], axis=2) if (trig and ng and na) else cost
            rc_set = set(fast_partial_assignment(g_xy, a_cal, legal, reject_sum)[0]) if trig else bset
            r_st = arm_st.step(time_us, cost_rc, legal, rc_set, *keys)

            a_pm, used_pm, _ = pose_mem.step(time_us, g_xy, a_xy, legal, a_cal, trig, rc_info, reject_sum)
            cost_pm = np.linalg.norm(g_xy[:, None, :] - a_pm[None, :, :], axis=2) if (used_pm and ng and na) else cost
            pm_set = set(fast_partial_assignment(g_xy, a_pm, legal, reject_sum)[0]) if used_pm else bset
            r_stp = arm_stp.step(time_us, cost_pm, legal, pm_set, *keys)

            for nm, robj, lim in [('fixed_2.0', r_f2, None), ('budget_0.5', r_b05, 0.5), ('budget_1.0', r_b1, 1.0), ('budget_st_rc_1.0', r_st, 1.0), ('budget_st_rc_plus_1.0', r_stp, 1.0)]:
                lv = float(robj.loss)
                if lv > max_loss[nm]:
                    max_loss[nm] = lv
                if lim is not None and lv > lim + 1e-6:
                    over_eta[nm] += 1

            preds = {
                'no_hist': bset, 'greedy_track_link': s_gtl, 'ema_soft_hist': s_ema,
                'kalman_sort': s_sort, 'ocsort_track': s_oc, 'bytetrack_2stage': s_byte,
                'coalign_posesmooth': s_ca, 'fixed_2.0': set(r_f2.pairs), 'budget_0.5': set(r_b05.pairs),
                'budget_1.0': set(r_b1.pairs), 'rc_only': rc_set, 'budget_st_rc_1.0': set(r_st.pairs),
                'budget_st_rc_plus_1.0': set(r_stp.pairs),
            }
            for m, ps in preds.items():
                ps_set = set(ps)
                tp = len(ps_set & fr['true_edges'])
                tot[m]['tp'] += tp; tot[m]['fp'] += len(ps_set - fr['true_edges']); tot[m]['fn'] += fr['n_gt'] - tp

    res = {}
    for m, c in tot.items():
        p = c['tp'] / (c['tp'] + c['fp']) if (c['tp'] + c['fp']) else 0.0
        r = c['tp'] / (c['tp'] + c['fn']) if (c['tp'] + c['fn']) else 0.0
        f1 = 2 * c['tp'] / (2 * c['tp'] + c['fp'] + c['fn']) if (2 * c['tp'] + c['fp'] + c['fn']) else 0.0
        res[m] = {'f1': round(f1, 6), 'precision': round(p, 6), 'recall': round(r, 6), 'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn']}
    return {'methods': res, 'max_loss_m': {k: round(v, 4) for k, v in max_loss.items()}, 'over_eta': over_eta}


def main() -> None:
    t0 = time.perf_counter()
    frames_by_scene, stats = load_v2u4real_val()
    print('=== REAL-WORLD V2U4Real/val STATS ===', json.dumps(stats, ensure_ascii=False, indent=2), flush=True)

    cache_p = Path('/tmp/rjy_work/v5_v2u4real_ch3_cache.json')
    from hashlib import sha256 as _sha256
    cache_fp = {
        'n_scenes': stats['n_scenes'],
        'n_frames': stats['n_frames'],
        'total_shared_gt': stats['total_shared_gt'],
        'script_sha256': _sha256(Path(__file__).read_bytes()).hexdigest()[:16],
    }
    use_cache = False
    if cache_p.exists():
        cc = json.loads(cache_p.read_text(encoding='utf-8'))
        if cc.get('fingerprint') == cache_fp:
            ch3_main, ch3_abl = cc['ch3_main'], cc['ch3_abl']
            use_cache = True
            print('Loaded verified cached Suite 1 from', cache_p, flush=True)
        else:
            print('Cache fingerprint mismatch; recomputing Suite 1...', flush=True)
    if not use_cache:
        print('\n=== SUITE 1: Real-World V2U4Real Ch 3 (10 Methods, D0..D4 + 8-Arm Ablation) ===', flush=True)
        ch3_main, ch3_abl = run_ch3_v2u4real(frames_by_scene)
        cache_p.write_text(json.dumps({'fingerprint': cache_fp, 'ch3_main': ch3_main, 'ch3_abl': ch3_abl}, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n=== SUITE 2: Real-World V2U4Real Ch 4 (13 Standalone + 10 Same-Frontend RC+X + CV-IDSW) ===', flush=True)
    regimes = [
        ('R0_clean', dict(), [42]),
        ('R1_drift_2.5_10', dict(dx=2.0, dy=1.5, yaw_deg=10.0), [42]),
        ('R2_drift_5.0_22', dict(dx=4.0, dy=3.0, yaw_deg=22.0), [42]),
        ('R3_jitter_1.5_6', dict(jitter_xy=1.5, jitter_yaw=6.0), [42, 43, 44]),
        ('R5_mixed_drift_jitter_idswap', dict(dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=0.35), [42, 43, 44]),
        ('R6_abrupt_pose_switch', dict(abrupt_switch=True), [42]),
    ]
    ch4_standalone = {}
    ch4_same_fe = {}
    for rn, kw, seeds in regimes:
        # Standalone 13 methods
        s_runs = [eval_standalone_v2u(frames_by_scene, seed=s, **kw) for s in seeds]
        ms = list(s_runs[0]['methods'].keys())
        ch4_standalone[rn] = {
            'n_seeds': len(seeds),
            'summary': {m: {
                'mean_f1': round(statistics.mean(r['methods'][m]['f1'] for r in s_runs), 6),
                'mean_precision': round(statistics.mean(r['methods'][m]['precision'] for r in s_runs), 6),
                'mean_recall': round(statistics.mean(r['methods'][m]['recall'] for r in s_runs), 6),
            } for m in ms},
            'global_max_loss_m': {k: round(max(r['max_loss_m'][k] for r in s_runs), 4) for k in s_runs[0]['max_loss_m']},
            'total_over_eta': {k: sum(r['over_eta'][k] for r in s_runs) for k in s_runs[0]['over_eta']},
        }
        # Same-frontend 10 methods
        sf_runs = [eval_same_frontend_stream(frames_by_scene, seed=s, **kw) for s in seeds]
        ch4_same_fe[rn] = summarize_sf(sf_runs)
        sm = ch4_same_fe[rn]['summary']
        sa = ch4_standalone[rn]['summary']
        print(f"[V2U-CH4 {rn:28s}] NoHist={sa['no_hist']['mean_f1']*100:5.2f} | CoAlign={sa['coalign_posesmooth']['mean_f1']*100:5.2f} | "
              f"RC={sm['rc_only']['mean_f1']*100:5.2f} | RC+Greedy={sm['rc_greedy']['mean_f1']*100:5.2f}(ov={sm['rc_greedy']['total_over_eta']}) | "
              f"RC+OC={sm['rc_ocsort']['mean_f1']*100:5.2f}(ov={sm['rc_ocsort']['total_over_eta']}) | RC+CA={sm['rc_coalign_ema']['mean_f1']*100:5.2f}(ov={sm['rc_coalign_ema']['total_over_eta']}) | "
              f"ST+={sm['budget_st_rc_plus_1.0']['mean_f1']*100:5.2f}(ov={sm['budget_st_rc_plus_1.0']['total_over_eta']},idsw={sm['budget_st_rc_plus_1.0']['mean_cv_idsw']},assists={ch4_same_fe[rn]['mean_pose_assists']})", flush=True)

    out = {
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'dataset_stats': stats,
        'ch3_10methods_d0_d4': ch3_main,
        'ch3_8arm_ablation': ch3_abl,
        'ch4_13methods_standalone': ch4_standalone,
        'ch4_10methods_same_frontend': ch4_same_fe,
    }
    Path('/tmp/rjy_work/v5_v2u4real_realworld_suite.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nDONE v5_v2u4real_realworld_suite.json in {out["elapsed_s"]}s!', flush=True)


if __name__ == '__main__':
    main()
