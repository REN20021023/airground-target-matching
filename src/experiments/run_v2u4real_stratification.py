#!/usr/bin/env python3
"""Unified Topology-Strength Stratification on V2U4Real (CVPR 2026 Real-World Car-UAV LiDAR,
9 official val scenes, 2,474 frames, 3.84x ground-heavy clutter).

Evaluates Hungarian, RC-Only (Ch3), and Budget-ST-RC+ (Ch3+Ch4) across weak (<=2),
medium (3-5), and dense (>=6) co-visible target buckets under D0, D2XL (R2), and D4,
completing the unified 4-dataset apples-to-apples scientific comparison matrix.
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

from run_v5_v2u4real_realworld_suite import load_v2u4real_val  # noqa: E402
from run_vfm_multitask_experiments import (  # noqa: E402
    apply_drift_xy,
    apply_rigid_2d,
    compute_metrics,
    fast_partial_assignment,
    fit_rigid_2d,
    rigid_consensus_calibrate,
    weighted_partial_assignment,
)

OUT_JSON = ROOT / 'vfm_exp/v2u4real_stratification_results.json'


def bucket_name(n_gt: int) -> str:
    if n_gt <= 2:
        return 'weak_le2'
    if n_gt <= 5:
        return 'mid_3_5'
    return 'dense_ge6'


def eval_regime(frames_by_sc: dict, dx: float, dy: float, yaw: float) -> dict:
    methods = ['Hungarian', 'RC-Only', 'Budget-ST-RC+']
    overall = {m: [0, 0, 0] for m in methods}
    buckets = {m: {b: [0, 0, 0] for b in ('weak_le2', 'mid_3_5', 'dense_ge6')} for m in methods}
    bucket_frames = {'weak_le2': 0, 'mid_3_5': 0, 'dense_ge6': 0}
    over_budget = 0
    max_loss = 0.0

    for sc_name, flist in sorted(frames_by_sc.items()):
        edge_hist: dict[tuple[str, str], tuple[float, float]] = {}
        pose_mem = None
        for fr in flist:
            ts_s = fr['time_us'] * 1e-6
            g_xy = fr['g_centers'][:, :2]
            a_xy = apply_drift_xy(fr['a_centers'][:, :2], dx, dy, yaw)
            legal = np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :]
            te = fr['true_edges']
            n_gt = int(fr['n_gt'])
            b = bucket_name(n_gt)
            bucket_frames[b] += 1

            # 1. Hungarian
            p_h = set(fast_partial_assignment(g_xy, a_xy, legal, 4.0)[0])

            # 2. RC-Only (Ch3)
            a_rc, acc_rc, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
            p_rc = set(fast_partial_assignment(g_xy, a_rc, legal, 4.0)[0])

            # 3. Budget-ST-RC+ (Ch3 + Ch4)
            a_st = a_rc
            if acc_rc and len(p_rc) >= 3:
                src = np.array([a_xy[j] for _, j in p_rc], dtype=np.float64)
                dst = np.array([g_xy[i] for i, _ in p_rc], dtype=np.float64)
                Rm, tm, _ = fit_rigid_2d(src, dst)
                pose_mem = (Rm, tm, ts_s)
            elif not acc_rc and pose_mem is not None and (ts_s - pose_mem[2]) <= 2.0 and len(a_xy):
                a_cand = apply_rigid_2d(a_xy, pose_mem[0], pose_mem[1])
                _, obj0 = fast_partial_assignment(g_xy, a_rc, legal, 4.0)
                p_pm, obj_pm = fast_partial_assignment(g_xy, a_cand, legal, 4.0)
                if len(p_pm) >= 2 and obj_pm >= obj0 + 0.6:
                    a_st = a_cand

            dist_st = np.linalg.norm(g_xy[:, None, :] - a_st[None, :, :], axis=2) if len(g_xy) and len(a_st) else np.zeros((len(g_xy), len(a_st)))
            gain_cur = np.where(legal & (dist_st <= 4.0), 4.0 - dist_st, -1.0)
            x0_t, j0 = weighted_partial_assignment(gain_cur, legal)
            x0 = set(x0_t)

            gk, ak = fr['g_keys'], fr['a_keys']
            eta, lam_max = 1.0, 0.85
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
                            rv = rec[0] * np.exp(-dt / 0.5)
                            R_mat[i, j] = rv
                            if (i, j) not in x0:
                                A_t += rv
            w_t = lam_max if A_t <= 1e-12 else min(lam_max, eta / A_t)
            gain_tot = np.where(legal & (gain_cur + w_t * R_mat > 0.0), gain_cur + w_t * R_mat, -1.0)
            p_st = set(weighted_partial_assignment(gain_tot, legal)[0])

            j_xs = sum(float(gain_cur[i, j]) for i, j in p_st if gain_cur[i, j] > 0.0)
            loss = max(0.0, j0 - j_xs)
            if loss > max_loss:
                max_loss = loss
            if loss > eta + 1e-6:
                over_budget += 1
            for i, j in x0:
                if gain_cur[i, j] >= 1.5:
                    edge_hist[(gk[i], ak[j])] = (min(1.0, float(gain_cur[i, j]) / 4.0), ts_s)

            for m, pred in (('Hungarian', p_h), ('RC-Only', p_rc), ('Budget-ST-RC+', p_st)):
                tp = len(pred & te)
                fp = len(pred - te)
                fn = n_gt - tp
                overall[m][0] += tp; overall[m][1] += fp; overall[m][2] += fn
                buckets[m][b][0] += tp; buckets[m][b][1] += fp; buckets[m][b][2] += fn

    def fmt(c):
        tp, fp, fn = c
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-12, p + r)
        return {'f1': round(100 * f1, 2), 'prec': round(100 * p, 2), 'rec': round(100 * r, 2), 'tp': tp, 'fp': fp, 'fn': fn}

    return {
        'bucket_frames': bucket_frames,
        'overall': {m: fmt(overall[m]) for m in methods},
        'strat': {m: {b: fmt(buckets[m][b]) for b in ('weak_le2', 'mid_3_5', 'dense_ge6')} for m in methods},
        'over_budget_frames': over_budget,
        'max_step_loss': round(max_loss, 4),
    }


def main():
    t0 = time.time()
    frames_by_sc, stats = load_v2u4real_val()
    print(f'[V2U4Real] Loaded {stats["n_scenes"]} scenes, {stats["n_frames"]} frames, GT={stats["total_shared_gt"]}', flush=True)
    regimes = {
        'D0': (0.0, 0.0, 0.0),
        'D2': (2.0, 1.5, 10.0),
        'D2XL': (4.0, 3.0, 22.0),
        'D4': (6.4, 4.8, 32.0),
    }
    res = {}
    for rn, (dx, dy, yaw) in regimes.items():
        r = eval_regime(frames_by_sc, dx, dy, yaw)
        res[rn] = r
        print(f'  [{rn}] Overall: Hung={r["overall"]["Hungarian"]["f1"]:5.2f} | RC={r["overall"]["RC-Only"]["f1"]:5.2f} | '
              f'BudgetST={r["overall"]["Budget-ST-RC+"]["f1"]:5.2f} | over={r["over_budget_frames"]}', flush=True)
        for b in ('weak_le2', 'mid_3_5', 'dense_ge6'):
            print(f'     {b:10s} (n={r["bucket_frames"][b]:4d}): Hung={r["strat"]["Hungarian"][b]["f1"]:5.2f} | '
                  f'RC={r["strat"]["RC-Only"][b]["f1"]:5.2f} | BudgetST={r["strat"]["Budget-ST-RC+"][b]["f1"]:5.2f}', flush=True)

    out = {'dataset_stats': stats, 'regimes': res, 'elapsed_s': round(time.time() - t0, 2)}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'[DONE] Saved {OUT_JSON} in {out["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
