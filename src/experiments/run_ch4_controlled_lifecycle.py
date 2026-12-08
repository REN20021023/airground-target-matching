#!/usr/bin/env python3
"""Ch4 Strictly Controlled Same-Graph Ablation & Target Lifecycle Tracking
on Griffin-25m Official Validation Set (10 scenes, 1,490 frames, ZERO detector training overlap).

Addresses every methodological point cleanly:
1. FIXED scene-level rotation reference point (scene_pivot) — eliminates per-frame centroid jitter.
2. IDENTICAL candidate graph & IDENTICAL frozen Ch4 implementation (HistoryArm + CausalPoseMemory)
   comparing: (a) No-History (single-frame), (b) Edge-History Only (Budget-ST-RC),
   (c) Dual-Layer Memory (Budget-ST-RC+) across R0 (clean), R2 (severe drift), R6 (abrupt switch),
   under BOTH Pure-Geometry (RC) and VFM-Enhanced (VFM-RC) frontends!
3. Saves per-frame physical-target (gt_inst_id) matching states across all 1,490 frames, computes
   exact Dropout->Reappearance Re-association Rate & Recovery Latency, and exports real success &
   failure target lifecycle timelines for publication-quality visualization.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import json
from math import cos, radians, sin
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path('/root/rjy')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/tmp/rjy_work')
sys.path.insert(0, str(ROOT / 'vfm_exp'))

from experiments_real.ch4_budget_history.run_experiment import (  # noqa: E402
    Config, HistoryArm,
)
from run_ch3_rc_re_breakthrough import (  # noqa: E402
    fast_partial_assignment, rigid_consensus_calibrate,
)
from run_v5_ch3_ch4_calibrated_showdown import (  # noqa: E402
    CausalPoseMemory, obj_value,
)
from run_v6_comprehensive_audit_suite import load_griffin25m_official_val  # noqa: E402
from run_vfm_multitask_experiments import (  # noqa: E402
    compute_vfm_affinity, load_vfm_cache, match_vfm_rc_re_plus, weighted_partial_assignment,
)


def perturb_fixed_pivot(a_centers: np.ndarray, pivot: np.ndarray, dx: float, dy: float, yaw_deg: float) -> np.ndarray:
    """Apply SE(2) drift around a FIXED scene-level pivot (physically faithful UAV rigid offset)."""
    if len(a_centers) == 0 or (dx == 0.0 and dy == 0.0 and yaw_deg == 0.0):
        return a_centers[:, :2].copy() if len(a_centers) else np.zeros((0, 2), dtype=np.float64)
    theta = radians(yaw_deg)
    c, s = cos(theta), sin(theta)
    rel = a_centers[:, :2] - pivot[None, :]
    rot = np.column_stack((c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]))
    return pivot[None, :] + rot + np.array([dx, dy], dtype=np.float64)


def run_controlled_suite(frames_by_scene: dict, vfm_map: dict | None = None, *, label: str = 'geo') -> dict:
    """Run strictly controlled 3-arm ablation (No-History / Edge-Only / Dual-Layer)
    with identical candidate graph, fixed scene pivot, and frozen Ch4 HistoryArm + CausalPoseMemory."""
    cfg = Config()
    eta = 1.0
    reject_sum = 4.0
    regimes = [
        ('R0', 0.0, 0.0, 0.0, False),
        ('R2', 4.0, 3.0, 22.0, False),
        ('R6', 4.0, 3.0, 22.0, True),
    ]

    # Precompute fixed scene-level rotation pivot for every scene
    scene_pivots = {}
    for sc, flist in frames_by_scene.items():
        pts = [fr['a_centers'][:, :2] for fr in flist if len(fr['a_centers'])]
        scene_pivots[sc] = np.vstack(pts).mean(axis=0) if pts else np.zeros(2, dtype=np.float64)

    summary = {}
    lifecycle_cases = {}

    for rname, dx, dy, yaw_deg, abrupt in regimes:
        arms = ('no_hist', 'edge_only', 'dual_mem')
        totals = {a: Counter() for a in arms}
        max_loss = {a: 0.0 for a in arms}
        over_eta = {a: 0 for a in arms}
        pose_assists = 0
        # Track target lifecycle events across scenes
        # For each (sc, gid): list of frame records
        timelines: dict[tuple[str, str], list[dict]] = defaultdict(list)

        for sc, flist in sorted(frames_by_scene.items()):
            pivot = scene_pivots[sc]
            arm_edge = HistoryArm('budget_hist', replace(cfg, eta=eta))
            arm_dual = HistoryArm('budget_hist', replace(cfg, eta=eta))
            pose_mem = CausalPoseMemory()
            n_f = len(flist)

            for idx, fr in enumerate(flist):
                time_us = fr['time_us']
                g_c, a_c = fr['g_centers'], fr['a_centers']
                g_cls, a_cls = fr['g_classes'], fr['a_classes']
                k0, k1 = fr['g_keys'], fr['a_keys']
                true_edges = fr['true_edges']
                n_gt = fr['n_gt']
                g_true_inst = fr['g_true_inst']
                a_true_inst = fr['a_true_inst']

                if abrupt:
                    if idx < n_f // 3:
                        fdx, fdy, fyaw = 4.0, 3.0, 22.0
                    elif idx < 2 * n_f // 3:
                        fdx, fdy, fyaw = 0.0, 0.0, 0.0
                    else:
                        fdx, fdy, fyaw = -3.0, 2.5, -15.0
                else:
                    fdx, fdy, fyaw = dx, dy, yaw_deg

                g_xy = g_c[:, :2] if len(g_c) else np.zeros((0, 2), dtype=np.float64)
                a_xy = perturb_fixed_pivot(a_c, pivot, fdx, fdy, fyaw)
                ng, na = len(g_xy), len(a_xy)
                legal = (
                    np.asarray(g_cls, dtype=str)[:, None] == np.asarray(a_cls, dtype=str)[None, :]
                    if (ng and na) else np.zeros((ng, na), dtype=bool)
                )

                # Frontend calibration (pure geo RC or VFM-RC, NO Arch-B mismatch!)
                if vfm_map is not None:
                    vfm = vfm_map[fr['token']]
                    aff, _ = compute_vfm_affinity(vfm, legal, backbone='dual', use_dual_softmax=True)
                    _, a_cal, trig, _ = match_vfm_rc_re_plus(
                        g_xy, a_xy, legal, vfm,
                        use_hyp_prior=True, use_sparse_rescue=False, use_post_fusion=True,
                    )
                    # Also get rc_info for CausalPoseMemory compatibility
                    _, trig_geo, rc_info = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
                    if not trig:
                        a_cal = a_xy
                    # Effective cost on calibrated graph: cost_eff = dist - 1.20 * aff (so gain = 4.0 - cost_eff)
                    # Clip cost_eff >= 0 to stay compatible with HistoryArm's cost matrix
                    def eff_cost(a_pts):
                        if not (ng and na):
                            return np.zeros((ng, na), dtype=np.float64)
                        d = np.linalg.norm(g_xy[:, None, :] - a_pts[None, :, :], axis=2)
                        c = np.where(d <= 4.6, np.maximum(0.0, d - 1.20 * aff), d)
                        return c
                else:
                    a_cal, trig, rc_info = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
                    if not trig:
                        a_cal = a_xy
                    def eff_cost(a_pts):
                        if not (ng and na):
                            return np.zeros((ng, na), dtype=np.float64)
                        return np.linalg.norm(g_xy[:, None, :] - a_pts[None, :, :], axis=2)

                # 1. No-History (exact baseline X0 on the calibrated graph)
                cost_rc = eff_cost(a_cal)
                gain_rc = np.where(legal, reject_sum - cost_rc, -1e9)
                p_rc, j0_rc = weighted_partial_assignment(gain_rc, legal)
                s_nohist = set(p_rc)

                # 2. Edge-History Only (Budget-ST-RC) on EXACT SAME cost_rc & s_nohist
                r_edge = arm_edge.step(time_us, cost_rc, legal, s_nohist, k0, k1)
                s_edge = set(r_edge.pairs)

                # 3. Dual-Layer Memory (Budget-ST-RC+): CausalPoseMemory + HistoryArm
                a_pm, used_pm, tag_pm = pose_mem.step(time_us, g_xy, a_xy, legal, a_cal, trig, rc_info, reject_sum)
                pm_rescued = tag_pm.startswith('pose_mem')
                if pm_rescued:
                    pose_assists += 1
                a_use_pm = a_pm if used_pm else a_xy
                cost_pm = eff_cost(a_use_pm)
                gain_pm = np.where(legal, reject_sum - cost_pm, -1e9)
                p_pm, j0_pm = weighted_partial_assignment(gain_pm, legal)
                s_pm0 = set(p_pm)
                r_dual = arm_dual.step(time_us, cost_pm, legal, s_pm0, k0, k1)
                s_dual = set(r_dual.pairs)

                # Audit F1 & exact single-step budget loss on each method's frozen graph
                arm_preds = {
                    'no_hist': (s_nohist, 0.0),
                    'edge_only': (s_edge, float(r_edge.loss)),
                    'dual_mem': (s_dual, float(r_dual.loss)),
                }
                for a_name, (pred, loss) in arm_preds.items():
                    tp = len(pred & true_edges)
                    fp = len(pred - true_edges)
                    fn = n_gt - tp
                    fn_c = len(true_edges) - tp
                    totals[a_name]['tp'] += tp
                    totals[a_name]['fp'] += fp
                    totals[a_name]['fn'] += fn
                    totals[a_name]['fn_c'] += fn_c
                    if loss > max_loss[a_name]:
                        max_loss[a_name] = loss
                    if loss > eta + 1e-6:
                        over_eta[a_name] += 1

                # Record per-target lifecycle state for all physical targets detected on either side
                g_by_inst = {gid: i for i, gid in g_true_inst.items()}
                a_by_inst = {aid: j for j, aid in a_true_inst.items()}
                all_insts = set(g_by_inst) | set(a_by_inst)
                for inst in all_insts:
                    has_g = inst in g_by_inst
                    has_a = inst in a_by_inst
                    gi = g_by_inst.get(inst)
                    aj = a_by_inst.get(inst)
                    vis = 'both' if (has_g and has_a) else ('g_only' if has_g else 'a_only')
                    # True matchable edge?
                    te_pair = (gi, aj) if (has_g and has_a and (gi, aj) in true_edges) else None
                    def st_of(pred_set):
                        if te_pair is None:
                            return 'na'
                        if te_pair in pred_set:
                            return 'tp'
                        # Check if gi or aj got falsely matched to wrong partner
                        if any(i == gi or j == aj for i, j in pred_set):
                            return 'fp'
                        return 'fn'
                    timelines[(sc, inst)].append({
                        'f': idx, 't_s': round(time_us * 1e-6, 3),
                        'vis': vis, 'trig': bool(trig), 'pm': bool(pm_rescued),
                        'no_hist': st_of(s_nohist),
                        'edge_only': st_of(s_edge),
                        'dual_mem': st_of(s_dual),
                    })

        # Compute aggregate metrics
        reg_res = {'pose_assists': pose_assists}
        for a_name in arms:
            c = totals[a_name]
            tp, fp, fn, fn_c = c['tp'], c['fp'], c['fn'], c['fn_c']
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f1 = 2 * p * r / max(p + r, 1e-12)
            rc = tp / max(tp + fn_c, 1)
            f1c = 2 * p * rc / max(p + rc, 1e-12)
            reg_res[a_name] = {
                'f1': round(100 * f1, 2), 'p': round(100 * p, 2), 'r': round(100 * r, 2),
                'cond_f1': round(100 * f1c, 2),
                'tp': tp, 'fp': fp, 'fn': fn,
                'max_loss': round(max_loss[a_name], 4), 'over_budget': over_eta[a_name],
            }

        # Compute Dropout -> Reappearance Re-association Rate & Recovery Latency!
        # Definition: A physical target was previously co-visible & matched (by dual_mem or no_hist)
        # at frame f_prev, then experienced >=1 frame where it was NOT co-visible (detection dropout
        # on ground or aerial or both, i.e., vis != 'both' or frame gap > 1), and then reappeared
        # as co-visible ('both') at frame f_re!
        reassoc = {a: {'events': 0, 'imm_hit': 0, 'win3_hit': 0, 'latencies_f': [], 'latencies_s': []} for a in arms}
        best_success = []
        best_failure = []

        for (sc, inst), seq in timelines.items():
            # Map frame index -> record
            by_f = {rec['f']: rec for rec in seq}
            f_min, f_max = seq[0]['f'], seq[-1]['f']
            # Build dense timeline over [f_min, f_max]
            dense = []
            for f in range(f_min, f_max + 1):
                if f in by_f:
                    dense.append(by_f[f])
                else:
                    dense.append({
                        'f': f, 't_s': None, 'vis': 'none', 'trig': False, 'pm': False,
                        'no_hist': 'na', 'edge_only': 'na', 'dual_mem': 'na',
                    })

            # Find dropout -> reappearance episodes
            seen_both_matched = False
            in_gap = False
            gap_len = 0
            for pos, rec in enumerate(dense):
                if rec['vis'] != 'both':
                    if seen_both_matched:
                        in_gap = True
                        gap_len += 1
                else:
                    if seen_both_matched and in_gap and gap_len >= 1:
                        # Reappearance event at pos!
                        t0_s = rec['t_s']
                        for a_name in arms:
                            reassoc[a_name]['events'] += 1
                            if rec[a_name] == 'tp':
                                reassoc[a_name]['imm_hit'] += 1
                            # Search within next 5 co-visible frames (or up to 5 frames ahead) for first TP
                            found_lat = None
                            found_dt = None
                            for k in range(0, min(6, len(dense) - pos)):
                                r_k = dense[pos + k]
                                if r_k['vis'] == 'both' and r_k[a_name] == 'tp':
                                    found_lat = k
                                    found_dt = max(0.0, (r_k['t_s'] - t0_s)) if (r_k['t_s'] is not None and t0_s is not None) else k * 0.1
                                    break
                            if found_lat is not None:
                                if found_lat <= 2:
                                    reassoc[a_name]['win3_hit'] += 1
                                reassoc[a_name]['latencies_f'].append(found_lat)
                                reassoc[a_name]['latencies_s'].append(found_dt)

                        # Candidate SUCCESS case: dual_mem rescues immediately (or during reappearance) while no_hist FAILS!
                        if rec['dual_mem'] == 'tp' and rec['no_hist'] != 'tp':
                            w_lo = max(0, pos - gap_len - 5)
                            w_hi = min(len(dense), pos + 8)
                            window = dense[w_lo:w_hi]
                            # Score by richness: clear pre-visible, crisp 1-6 frame gap, clear recovery!
                            n_pre_tp = sum(1 for x in dense[w_lo:pos - gap_len] if x['vis'] == 'both' and x['dual_mem'] == 'tp')
                            n_help = sum(1 for x in window if x['vis'] == 'both' and x['dual_mem'] == 'tp' and x['no_hist'] != 'tp')
                            if n_pre_tp >= 2 and 1 <= gap_len <= 8:
                                best_success.append((n_help * 10 + n_pre_tp - abs(gap_len - 3), sc, inst, gap_len, rec['f'], window))

                        # Candidate FAILURE case: target reappears after dropout, BOTH no_hist and dual_mem FAIL on reappearance!
                        if rec['dual_mem'] != 'tp' and rec['no_hist'] != 'tp':
                            w_lo = max(0, pos - gap_len - 5)
                            w_hi = min(len(dense), pos + 8)
                            window = dense[w_lo:w_hi]
                            n_pre_tp = sum(1 for x in dense[w_lo:pos - gap_len] if x['vis'] == 'both' and x['dual_mem'] == 'tp')
                            n_miss = sum(1 for x in dense[pos:w_hi] if x['vis'] == 'both' and x['dual_mem'] != 'tp')
                            if n_pre_tp >= 2 and 2 <= gap_len <= 18 and n_miss >= 1:
                                best_failure.append((n_miss * 5 + n_pre_tp, sc, inst, gap_len, rec['f'], window))

                        in_gap = False
                        gap_len = 0
                    # Update whether this target has ever been matched while co-visible
                    if rec['no_hist'] == 'tp' or rec['dual_mem'] == 'tp':
                        seen_both_matched = True

        # Summarize reconnection metrics
        reassoc_sum = {}
        for a_name in arms:
            ra = reassoc[a_name]
            ev = max(ra['events'], 1)
            reassoc_sum[a_name] = {
                'events': ra['events'],
                'imm_hits': ra['imm_hit'],
                'imm_rate_pct': round(100.0 * ra['imm_hit'] / ev, 2),
                'win3_rate_pct': round(100.0 * ra['win3_hit'] / ev, 2),
                'mean_lat_frames': round(float(np.mean(ra['latencies_f'])), 2) if ra['latencies_f'] else None,
                'mean_lat_s': round(float(np.mean(ra['latencies_s'])), 3) if ra['latencies_s'] else None,
            }
        reg_res['reassoc'] = reassoc_sum

        # Also count frame-target level help breakdown (dual vs no_hist across all co-visible targets)
        dual_only_tp = edge_only_tp = both_tp = nohist_only_tp = pm_help_tp = edge_help_tp = 0
        for seq in timelines.values():
            for rec in seq:
                if rec['vis'] != 'both':
                    continue
                nh, eg, du = rec['no_hist'] == 'tp', rec['edge_only'] == 'tp', rec['dual_mem'] == 'tp'
                if du and nh:
                    both_tp += 1
                elif du and not nh:
                    dual_only_tp += 1
                    if rec['pm']:
                        pm_help_tp += 1
                    elif eg:
                        edge_help_tp += 1
                elif nh and not du:
                    nohist_only_tp += 1
                if eg and not nh:
                    edge_only_tp += 1
        reg_res['target_frame_breakdown'] = {
            'both_tp': both_tp,
            'dual_rescued_tp': dual_only_tp,
            'pm_rescued_tp': pm_help_tp,
            'edge_only_rescued_tp': edge_only_tp,
            'nohist_only_tp': nohist_only_tp,
            'net_dual_gain_tp': dual_only_tp - nohist_only_tp,
        }

        summary[rname] = reg_res
        best_success.sort(key=lambda x: -x[0])
        best_failure.sort(key=lambda x: -x[0])
        lifecycle_cases[rname] = {
            'success': [
                {'score': x[0], 'scene': x[1], 'inst': x[2], 'gap_len': x[3], 'reappear_f': x[4], 'window': x[5]}
                for x in best_success[:5]
            ],
            'failure': [
                {'score': x[0], 'scene': x[1], 'inst': x[2], 'gap_len': x[3], 'reappear_f': x[4], 'window': x[5]}
                for x in best_failure[:5]
            ],
        }
        print(f'[{label} | {rname}] NoHist={reg_res["no_hist"]["f1"]:.2f}% | Edge={reg_res["edge_only"]["f1"]:.2f}% (ob={reg_res["edge_only"]["over_budget"]}) | Dual={reg_res["dual_mem"]["f1"]:.2f}% (ob={reg_res["dual_mem"]["over_budget"]}, pm={pose_assists}) | Reassoc imm: {reassoc_sum["no_hist"]["imm_rate_pct"]:.1f}%->{reassoc_sum["edge_only"]["imm_rate_pct"]:.1f}%->{reassoc_sum["dual_mem"]["imm_rate_pct"]:.1f}% (n={reassoc_sum["dual_mem"]["events"]})', flush=True)

    return {'summary': summary, 'cases': lifecycle_cases}


def main():
    t0 = time.time()
    print('Loading Griffin-25m Official Validation Set (10 scenes, 1,490 frames)...', flush=True)
    frames_by_scene, stats = load_griffin25m_official_val()
    vfm_map = load_vfm_cache('unseen_val10')
    print(f'Loaded {stats["n_scenes"]} scenes, {stats["n_frames"]} frames, {stats["total_shared_gt"]} shared GT.', flush=True)

    res_geo = run_controlled_suite(frames_by_scene, vfm_map=None, label='Pure-Geo RC')
    res_vfm = run_controlled_suite(frames_by_scene, vfm_map=vfm_map, label='VFM-RC')

    out = {
        'dataset_stats': stats,
        'protocol': 'Fixed scene-level rotation pivot; identical candidate graph; frozen Ch4 HistoryArm (lam_max=2.0, eta=1.0, x0∩xs margin writeback) + CausalPoseMemory (2.0s)',
        'pure_geo': res_geo,
        'vfm_rc': res_vfm,
        'elapsed_s': round(time.time() - t0, 2),
    }
    out_p = ROOT / 'vfm_exp/ch4_controlled_lifecycle_results.json'
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved {out_p} in {out["elapsed_s"]} s', flush=True)


if __name__ == '__main__':
    main()
