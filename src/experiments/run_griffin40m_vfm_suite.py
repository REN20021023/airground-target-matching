#!/usr/bin/env python3
"""Multi-Architecture, Multi-Task VFM Cross-View Alignment Suite on Griffin-40m (High-Altitude 40m).

Dataset: Griffin-40m Local Seed-45 Scene-Disjoint 8-Scene Test Split (griffin_40m_scene_disjoint_v1)
  - 8 unseen scenes, 1,100 frames, 8,753 shared GT, 3.76x aerial-heavy REVERSE clutter (29.27 aerial vs 7.79 ground)
  - Real 1920x1080 40m multi-camera RGB crops (4 vehicle + 5 drone cameras including bottom)
  - Strictly ZERO-SHOT hyperparameter transfer from Griffin-25m Dev-5 (zero retuning on Griffin-40m!)

Runs the exact 4 tasks matching Griffin-25m:
  Task 0: Frozen VFM Cross-View Discrimination Diagnostic (CLIP vs DINOv2 vs Dual-VFM, Raw Cosine vs Dual-Softmax)
  Task 1 & 3: 12-Method x 7-Drift (D0..D4) Single-Frame Comparison & Ablation
  Task 2: Topology-Strength Stratification (Weak <=2 / Medium 3-5 / Dense >=6 co-visible)
  Task 4: Ch3 (RC-Only vs VFM-RC-RE+) -> Ch4 (Budget-ST-RC+) End-to-End Coupling across R0/R1/R2/R3/R5/R6 (0 violations)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path('/root/rjy')
for p in (str(ROOT), '/tmp/rjy_work', str(ROOT / 'vfm_exp')):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments_real.ch4_budget_history.run_experiment import Config, Tracker  # noqa: E402
from extract_griffin40m_vfm_features import build_exact_det_stream  # noqa: E402
from run_griffin40m_ch4_multibaseline_suite import SimpleObsWrapper  # noqa: E402
from run_vfm_multitask_experiments import (  # noqa: E402
    apply_drift_xy,
    compute_metrics,
    compute_vfm_affinity,
    eval_ch4_with_vfm_frontend,
    eval_single_frame_suite,
    eval_vfm_diagnostic,
    fast_partial_assignment,
    fit_rigid_2d,
    apply_rigid_2d,
    rigid_consensus_calibrate,
    weighted_partial_assignment,
)

FEAT_NPZ = ROOT / 'vfm_exp/features/griffin40m_test8_vfm.npz'
OUT_JSON = ROOT / 'vfm_exp/griffin40m_vfm_multitask_results.json'


def load_griffin40m_vfm_cache() -> dict[str, dict]:
    z = np.load(FEAT_NPZ, allow_pickle=False)
    toks = z['tokens']
    go, ao = z['g_offsets'], z['a_offsets']
    gv, av = z['g_valid'].astype(bool), z['a_valid'].astype(bool)
    gc, ac = z['g_clip'].astype(np.float32), z['a_clip'].astype(np.float32)
    gd, ad = z['g_dino'].astype(np.float32), z['a_dino'].astype(np.float32)
    ga, aa = z['g_area'].astype(np.float32), z['a_area'].astype(np.float32)
    out = {}
    for i, tok in enumerate(toks):
        gs, ge = int(go[i]), int(go[i + 1])
        as_, ae = int(ao[i]), int(ao[i + 1])
        out[str(tok)] = {
            'g_valid': gv[gs:ge],
            'a_valid': av[as_:ae],
            'g_clip': gc[gs:ge],
            'a_clip': ac[as_:ae],
            'g_dino': gd[gs:ge],
            'a_dino': ad[as_:ae],
            'g_areas': ga[gs:ge],
            'a_areas': aa[as_:ae],
        }
    return out


def build_griffin40m_frames_by_scene(cfg: Config) -> tuple[dict[str, list[dict]], dict]:
    raw_frames = build_exact_det_stream(det_seed=2026)
    by_sc_raw: dict[str, list[dict]] = {}
    for fr in raw_frames:
        by_sc_raw.setdefault(fr['scene'], []).append(fr)

    frames_by_scene: dict[str, list[dict]] = {}
    tot_f = tot_gt = tot_g = tot_a = 0
    for sc, fl in sorted(by_sc_raw.items()):
        tr_g = Tracker(f'{sc}/ground', cfg)
        tr_a = Tracker(f'{sc}/aerial', cfg)
        seq = []
        for fr in fl:
            ts = int(fr['timestamp'])
            g_xy = fr['g_xy']
            a_xyz = fr['a_xyz']
            g_c3 = np.hstack([g_xy, np.zeros((len(g_xy), 1))]) if len(g_xy) else np.zeros((0, 3))
            g_cls = tuple(fr['g_cls'])
            a_cls = tuple(fr['a_cls'])
            g_keys = tr_g.update(SimpleObsWrapper(g_c3, g_cls), ts)
            a_keys = tr_a.update(SimpleObsWrapper(a_xyz, a_cls), ts)
            te = set(fr['true_edges'])
            seq.append({
                'token': fr['token'],
                'scene': sc,
                'time_us': ts,
                'g_centers': g_c3,
                'a_centers': a_xyz,
                'g_classes': g_cls,
                'a_classes': a_cls,
                'g_keys': tuple(g_keys),
                'a_keys': tuple(a_keys),
                'true_edges': te,
                'n_gt': int(fr['n_gt']),
                'n_matchable': len(te),
            })
            tot_f += 1
            tot_gt += int(fr['n_gt'])
            tot_g += len(g_c3)
            tot_a += len(a_xyz)
        frames_by_scene[sc] = seq

    stats = {
        'dataset': 'Griffin-40m (griffin_40m_scene_disjoint_v1, 8 disjoint test scenes, det_seed=2026)',
        'n_scenes': len(frames_by_scene),
        'n_frames': tot_f,
        'total_shared_gt': tot_gt,
        'mean_shared_gt': round(tot_gt / max(1, tot_f), 2),
        'mean_ground_dets': round(tot_g / max(1, tot_f), 2),
        'mean_aerial_dets': round(tot_a / max(1, tot_f), 2),
        'aerial_to_ground_ratio': round(tot_a / max(1, tot_g), 2),
    }
    return frames_by_scene, stats


def eval_ch4_geo_only_comparison(frames_by_scene: dict) -> dict:
    """Also measure Pure-Geo RC-Only -> Budget-ST-RC+ on the EXACT SAME RNG streams as eval_ch4_with_vfm_frontend
    so we cleanly isolate Ch3 VFM gain vs Ch4 Budget-ST gain on Griffin-40m."""
    ch4_regimes = [
        ('R0', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False),
        ('R1', 2.0, 1.5, 10.0, 0.0, 0.0, 0.0, False),
        ('R2', 4.0, 3.0, 22.0, 0.0, 0.0, 0.0, False),
        ('R3', 0.0, 0.0, 0.0, 1.5, 6.0, 0.0, False),
        ('R5', 2.0, 1.5, 10.0, 1.0, 4.0, 0.35, False),
        ('R6', 4.0, 3.0, 22.0, 0.0, 0.0, 0.0, True),
    ]
    out = {}
    for rname, dx, dy, yaw, jxy, jyaw, idsw, abrupt in ch4_regimes:
        tp_st = fp_st = fn_st = 0
        over_b = 0
        max_l = 0.0
        for sc_name, flist in sorted(frames_by_scene.items()):
            rng = np.random.default_rng(abs(hash((sc_name, rname))) % (2**32))
            edge_hist: dict[tuple[str, str], tuple[float, float]] = {}
            pose_mem = None
            n_f = len(flist)
            for idx, fr in enumerate(flist):
                ts_s = fr['time_us'] * 1e-6
                if abrupt:
                    if idx < n_f // 3:
                        cdx, cdy, cyaw = 5.0, 3.5, 22.0
                    elif idx < 2 * n_f // 3:
                        cdx, cdy, cyaw = 0.0, 0.0, 0.0
                    else:
                        cdx, cdy, cyaw = -3.0, 2.5, -15.0
                else:
                    cdx, cdy, cyaw = dx, dy, yaw
                if jxy > 0:
                    cdx += float(rng.normal(0.0, jxy))
                    cdy += float(rng.normal(0.0, jxy))
                    cyaw += float(rng.normal(0.0, jyaw))

                g_xy = fr['g_centers'][:, :2]
                a_xy = apply_drift_xy(fr['a_centers'][:, :2], cdx, cdy, cyaw)
                legal = np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :]
                te = fr['true_edges']
                n_gt = fr['n_gt']

                gk = list(fr['g_keys'])
                ak = list(fr['a_keys'])
                if idsw > 0 and len(ak) >= 2:
                    for j1 in range(len(ak)):
                        if rng.random() < idsw:
                            cands = [j2 for j2 in range(len(ak)) if j2 != j1 and fr['a_classes'][j2] == fr['a_classes'][j1]]
                            if cands:
                                j2 = min(cands, key=lambda x: float(np.linalg.norm(a_xy[j1] - a_xy[x])))
                                ak[j1], ak[j2] = ak[j2], ak[j1]

                a_geo, acc_geo, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
                p_geo = set(fast_partial_assignment(g_xy, a_geo, legal, 4.0)[0])
                a_st = a_geo
                if acc_geo and len(p_geo) >= 3:
                    src = np.array([a_xy[j] for _, j in p_geo], dtype=np.float64)
                    dst = np.array([g_xy[i] for i, _ in p_geo], dtype=np.float64)
                    Rm, tm, _ = fit_rigid_2d(src, dst)
                    pose_mem = (Rm, tm, ts_s)
                elif not acc_geo and pose_mem is not None and (ts_s - pose_mem[2]) <= 2.0 and len(a_xy):
                    a_cand = apply_rigid_2d(a_xy, pose_mem[0], pose_mem[1])
                    _, obj0 = fast_partial_assignment(g_xy, a_geo, legal, 4.0)
                    p_pm, obj_pm = fast_partial_assignment(g_xy, a_cand, legal, 4.0)
                    if len(p_pm) >= 2 and obj_pm >= obj0 + 0.6:
                        a_st = a_cand

                dist_st = np.linalg.norm(g_xy[:, None, :] - a_st[None, :, :], axis=2) if len(g_xy) and len(a_st) else np.zeros((len(g_xy), len(a_st)))
                gain_cur = np.where(legal & (dist_st <= 4.0), 4.0 - dist_st, -1.0)
                x0_t, j0 = weighted_partial_assignment(gain_cur, legal)
                x0 = set(x0_t)

                eta = 1.0
                lam_max = 0.85
                ng, na = legal.shape
                R_mat = np.zeros((ng, na), dtype=np.float64)
                A_t = 0.0
                for i in range(ng):
                    for j in range(na):
                        if not legal[i, j]:
                            continue
                        rec = edge_hist.get((gk[i], ak[j]))
                        if rec is not None:
                            dt = ts_s - rec[1]
                            if 0.0 < dt <= 1.0 and gain_cur[i, j] >= -1.0:
                                r_val = rec[0] * np.exp(-dt / 0.5)
                                R_mat[i, j] = r_val
                                if (i, j) not in x0:
                                    A_t += r_val
                w_t = lam_max if A_t <= 1e-12 else min(lam_max, eta / A_t)
                gain_tot = np.where(legal & (gain_cur + w_t * R_mat > 0.0), gain_cur + w_t * R_mat, -1.0)
                xs = set(weighted_partial_assignment(gain_tot, legal)[0])
                j_xs = sum(float(gain_cur[i, j]) for i, j in xs if gain_cur[i, j] > 0.0)
                loss = max(0.0, j0 - j_xs)
                if loss > max_l:
                    max_l = loss
                if loss > eta + 1e-6:
                    over_b += 1
                for i, j in x0:
                    if gain_cur[i, j] >= 1.5:
                        edge_hist[(gk[i], ak[j])] = (min(1.0, float(gain_cur[i, j]) / 4.0), ts_s)

                tp_s = len(xs & te)
                tp_st += tp_s; fp_st += len(xs - te); fn_st += (n_gt - tp_s)
        out[rname] = {
            'RC-Only+Budget-ST': compute_metrics(tp_st, fp_st, fn_st, tp_st, fp_st, fn_st),
            'over_budget_frames': over_b,
            'max_step_loss': round(max_l, 4),
        }
    return out


def main():
    t0 = time.time()
    cfg = Config()
    print('[Griffin-40m] Loading VFM feature cache and building exact 1,100-frame stream...', flush=True)
    vfm_map = load_griffin40m_vfm_cache()
    frames_by_sc, stats = build_griffin40m_frames_by_scene(cfg)
    all_frames = [fr for fl in frames_by_sc.values() for fr in fl]
    print(f'[Griffin-40m] Stats: {stats}', flush=True)

    # Task 0: VFM Discrimination Diagnostic
    print('\n=== Task 0: Griffin-40m Frozen VFM Cross-View Discrimination ===', flush=True)
    t0_diag = eval_vfm_diagnostic(all_frames, vfm_map)
    for k, d in t0_diag.items():
        if isinstance(d, dict) and 'auroc' in d:
            print(f'  {k:24s}: AUROC={d["auroc"]:5.2f}% | Top-1={d["top1_acc"]:5.2f}%', flush=True)

    # Task 1, 2, 3: 12-Method x 7-Drift + Topology Stratification
    print('\n=== Task 1-3: Griffin-40m 12-Method x 7-Drift + Topology Stratification ===', flush=True)
    sf_res, strat_res = eval_single_frame_suite(all_frames, vfm_map)
    for m in sf_res['D0']:
        print(f'  {m:20s}: D0={sf_res["D0"][m]["f1"]:5.2f} | D2={sf_res["D2"][m]["f1"]:5.2f} | '
              f'D2XL={sf_res["D2XL"][m]["f1"]:5.2f} | D4={sf_res["D4"][m]["f1"]:5.2f} '
              f'(cond D2XL={sf_res["D2XL"][m]["cond_f1"]:5.2f})', flush=True)
    print('\n--- Griffin-40m Topology Stratification at D2XL ---', flush=True)
    for b in sorted(strat_res['D2XL']['RC-Only'].keys()):
        rc_b = strat_res['D2XL']['RC-Only'][b]['f1']
        vfm_b = strat_res['D2XL']['ArchD-VFM-RC-RE+'][b]['f1']
        print(f'  {b:12s}: RC-Only={rc_b:5.2f}% -> VFM-RC-RE+={vfm_b:5.2f}% (delta={vfm_b - rc_b:+.2f} pp)', flush=True)

    # Task 4: Ch3 -> Ch4 Coupling (both Pure-Geo and VFM-Coupled)
    print('\n=== Task 4: Griffin-40m Ch3 (VFM-RC-RE+) -> Ch4 (Budget-ST-RC+) ===', flush=True)
    ch4_vfm = eval_ch4_with_vfm_frontend(frames_by_sc, vfm_map)
    ch4_geo = eval_ch4_geo_only_comparison(frames_by_sc)
    for rn in ch4_vfm:
        d = ch4_vfm[rn]
        dg = ch4_geo[rn]
        d['RC-Only+Budget-ST'] = dg['RC-Only+Budget-ST']
        print(f'  {rn}: RC-Only={d["RC-Only"]["f1"]:5.2f} | VFM-RC-RE+={d["VFM-RC-RE+"]["f1"]:5.2f} | '
              f'Geo+BudgetST={dg["RC-Only+Budget-ST"]["f1"]:5.2f} | VFM+BudgetST={d["VFM-RC-RE++Budget-ST"]["f1"]:5.2f} | '
              f'over={d["over_budget_frames"]} maxL={d["max_step_loss"]}', flush=True)

    out = {
        'dataset_stats': stats,
        'task0_diagnostic': t0_diag,
        'task1_griffin40m_sf': sf_res,
        'task2_griffin40m_strat': strat_res,
        'task4_ch4_griffin40m': ch4_vfm,
        'elapsed_s': round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'\n[DONE] Saved {OUT_JSON} in {out["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
