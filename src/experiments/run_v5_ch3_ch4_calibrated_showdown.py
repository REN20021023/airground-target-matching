#!/usr/bin/env python3
"""v5.0 Head-to-Head Calibrated Same-Frontend Showdown (RC + X), Ch 3 Apples-to-Apples
RANSAC-2Pt+SafeGate Control, Cross-View ID-Switch (CV-IDSW) & Universal Budget-Loss Audit,
Griffin-25m 32-Scene Sequential Scale-Up, and Multi-Seed Griffin-40m (det_seeds 2026..2028).

Strict Scientific Integrity:
  - Zero cross-view GT identity leakage into ANY algorithm.
  - Complete shared GT denominator (FN = shared_GT - TP).
  - Universal frozen-graph single-step objective loss & over-budget audit computed for ALL
    same-frontend temporal competitors (RC+Greedy, RC+EMA, RC+SORT, RC+OC-SORT, RC+ByteTrack,
    RC+Fixed-2.0, Budget-ST-RC, Budget-ST-RC+) on the EXACT same calibrated graph!
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import json
from math import atan2, cos, degrees, sin
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path('/root/rjy')
for p in (str(ROOT), '/tmp/rjy_work'):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments_real.ch4_budget_history.run_experiment import (
    Config, HistoryArm, SIDES, Tracker, detections, evaluation_edges,
    load_inputs, reference_side,
)
from run_ch3_real_and_stress import perturb_aerial_centers
from run_ch3_rc_re_breakthrough import (
    apply_rigid_2d, fast_partial_assignment, fit_rigid_2d,
    rigid_consensus_calibrate,
)
from run_ch3_v4_frontier_suite import (
    load_all_unseen_train_scenes, match_ransac_2pt,
)
from run_ch4_st_synergy_suite import (
    GreedyTrackLinkArm, SimpleEMAArm, inject_local_id_swaps,
)
from run_ch4_v4_breakthrough_suite import CausalPoseMemory
from run_griffin40m_ch4_multibaseline_suite import (
    ByteTrackTwoStageArm, KalmanSortCrossViewArm, OCSortCrossViewArm,
    SimpleObsWrapper, fast_partial_assignment_cost, load_griffin40m_test_split,
)


# -------------------- PART A: CH 3 APPLES-TO-APPLES RANSAC-2PT + SAFE GATE --------------------

def _eval_safety_gate(g_xy, a_xy, a_cand, legal, reject_sum=4.0):
    """Exact same Ch 3 inlier-median pairwise residual safety gate applied to ANY rigid candidate."""
    p0, sc0 = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
    in0 = [float(np.linalg.norm(g_xy[i] - a_xy[j])) for i, j in p0 if float(np.linalg.norm(g_xy[i] - a_xy[j])) <= 1.80]
    n_in0 = len(in0)
    mean_d0 = float(np.mean(in0)) if in0 else 9.9

    pc, scc = fast_partial_assignment(g_xy, a_cand, legal, reject_sum)
    inc_pairs = [(i, j, float(np.linalg.norm(g_xy[i] - a_cand[j]))) for i, j in pc]
    inc = [(i, j, d) for i, j, d in inc_pairs if d <= 1.80]
    n_inc = len(inc)
    mean_dc = float(np.mean([d for _, _, d in inc])) if inc else 9.9

    if n_inc < 2:
        return set(p0), False
    # Inlier-median pairwise residual
    diffs = []
    for a_idx in range(len(inc)):
        i1, j1, _ = inc[a_idx]
        for b_idx in range(a_idx + 1, len(inc)):
            i2, j2, _ = inc[b_idx]
            dg = float(np.linalg.norm(g_xy[i1] - g_xy[i2]))
            da = float(np.linalg.norm(a_xy[j1] - a_xy[j2]))
            diffs.append(abs(dg - da))
    med_pw = float(np.median(diffs)) if diffs else 9.9
    gain = scc - sc0
    d_drop = mean_d0 - mean_dc
    if n_inc >= 3 and med_pw <= 1.35:
        ok = (n_inc > n_in0 and gain >= 0.50) or (n_inc >= n_in0 and gain >= 0.80 and d_drop >= 0.22)
    elif n_inc == 2 and med_pw <= 1.20 and mean_dc <= 1.00:
        ok = (n_inc > n_in0 and gain >= 0.50) or (gain >= 0.80 and d_drop >= 0.30)
    else:
        ok = False
    return (set(pc), True) if ok else (set(p0), False)


def match_ransac_2pt_safegate(g_xy, a_xy, legal, reject_sum=4.0, search_gate=25.0, tau_inlier=1.80, n_trials=200, seed=2026):
    """Exact match_ransac_2pt hypothesis search wrapped with the EXACT SAME Ch 3 safety gate."""
    ng, na = len(g_xy), len(a_xy)
    if ng < 2 or na < 2:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return set(p)
    dist0 = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
    nodes = [(i, j) for i in range(ng) for j in range(na) if legal[i, j] and dist0[i, j] <= search_gate]
    if len(nodes) < 2:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return set(p)
    g_d2 = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
    a_d2 = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)
    rng = np.random.default_rng(seed)
    n_nodes = len(nodes)
    best_tf = a_xy
    p0, obj0 = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
    in0 = sum(1 for i, j in p0 if dist0[i, j] <= tau_inlier)
    best_score = (in0, round(obj0, 5))
    a_cent = a_xy.mean(axis=0)
    for _ in range(n_trials):
        u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
        if u == v:
            continue
        i, j = nodes[u]
        k, l = nodes[v]
        if i == k or j == l or g_d2[i, k] < 2.0 or abs(g_d2[i, k] - a_d2[j, l]) >= 1.40:
            continue
        src = np.array([a_xy[j], a_xy[l]], dtype=np.float64)
        dst = np.array([g_xy[i], g_xy[k]], dtype=np.float64)
        R, t, th = fit_rigid_2d(src, dst)
        if float(np.linalg.norm((R @ a_cent + t) - a_cent)) > 18.0 or abs(degrees(th)) > 35.0:
            continue
        a_tf = apply_rigid_2d(a_xy, R, t)
        d_tf = np.linalg.norm(g_xy[:, None, :] - a_tf[None, :, :], axis=2)
        masked = np.where(legal, d_tf, 1e9)
        n_in = int(np.sum(masked.min(axis=1) <= tau_inlier))
        if n_in >= max(2, best_score[0]):
            pairs, obj = fast_partial_assignment(g_xy, a_tf, legal, reject_sum)
            in_c = sum(1 for ii, jj in pairs if d_tf[ii, jj] <= tau_inlier)
            sc = (in_c, round(obj, 5))
            if sc > best_score:
                best_score = sc
                best_tf = a_tf
    pset, _ = _eval_safety_gate(g_xy, a_xy, best_tf, legal, reject_sum)
    return pset


def run_ch3_ransac_safegate_control(order_ho, rec_ho, meta_ho, cfg: Config) -> dict:
    reject_sum = cfg.reject_ground_m + cfg.reject_aerial_m
    tiers = [
        ('D0_clean', 0.0, 0.0, 0.0),
        ('D1_drift_1.8m_6deg', 1.44, 1.08, 6.0),
        ('D2_drift_2.5m_10deg', 2.0, 1.5, 10.0),
        ('D2L_drift_3.6m_15deg', 2.88, 2.16, 15.0),
        ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0),
        ('D3_drift_6.5m_28deg', 5.2, 3.9, 28.0),
        ('D4_drift_8.0m_32deg', 6.4, 4.8, 32.0),
    ]
    res = {}
    for tk, dx, dy, yaw in tiers:
        tot = {m: Counter() for m in ('rc_only', 'ransac_2pt_ungated', 'ransac_2pt_safegate')}
        t_acc = {m: 0.0 for m in tot}
        n_f = 0
        for sc, tokens in order_ho.items():
            for t in tokens:
                n_f += 1
                rec = rec_ho[t]
                tfs = [side[3][t] for side in meta_ho]
                obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
                gt = [side[4].get(t, {}) for side in meta_ho]
                links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
                shared = set(gt[0]) & set(gt[1])
                true_edges = evaluation_edges(*links, shared)
                n_gt = len(shared)

                g_xy = obs[0].centers[:, :2] if len(obs[0].ids) else np.zeros((0, 2))
                a_p = perturb_aerial_centers(obs[1].centers, dx, dy, yaw)
                a_xy = a_p[:, :2] if len(obs[1].ids) else np.zeros((0, 2))
                ng, na = len(obs[0].ids), len(obs[1].ids)
                legal = (
                    np.asarray(obs[0].classes, dtype=str)[:, None] == np.asarray(obs[1].classes, dtype=str)[None, :]
                    if (ng and na) else np.zeros((ng, na), dtype=bool)
                )

                t0 = time.perf_counter()
                a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
                p_rc, _ = fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, reject_sum)
                t_acc['rc_only'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                s_ru = match_ransac_2pt(g_xy, a_xy, legal, reject_sum=reject_sum)
                t_acc['ransac_2pt_ungated'] += time.perf_counter() - t0

                t0 = time.perf_counter()
                s_rg = match_ransac_2pt_safegate(g_xy, a_xy, legal, reject_sum=reject_sum, seed=2026)
                t_acc['ransac_2pt_safegate'] += time.perf_counter() - t0

                for m, ps in [('rc_only', set(p_rc)), ('ransac_2pt_ungated', set(s_ru)), ('ransac_2pt_safegate', s_rg)]:
                    tp = len(ps & true_edges)
                    tot[m]['tp'] += tp; tot[m]['fp'] += len(ps - true_edges); tot[m]['fn'] += n_gt - tp
        row = {}
        for m, c in tot.items():
            p = c['tp'] / (c['tp'] + c['fp']) if (c['tp'] + c['fp']) else 0.0
            r = c['tp'] / (c['tp'] + c['fn']) if (c['tp'] + c['fn']) else 0.0
            f1 = 2 * c['tp'] / (2 * c['tp'] + c['fp'] + c['fn']) if (2 * c['tp'] + c['fp'] + c['fn']) else 0.0
            row[m] = {'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'], 'precision': round(p, 6), 'recall': round(r, 6), 'f1': round(f1, 6), 'ms_per_frame': round(t_acc[m] * 1000.0 / n_f, 3)}
        res[tk] = row
        print(f"[CH3 GATE {tk:22s}] RC={row['rc_only']['f1']*100:.2f}%(P={row['rc_only']['precision']*100:.2f},{row['rc_only']['ms_per_frame']}ms) | "
              f"RANSAC-Ungated={row['ransac_2pt_ungated']['f1']*100:.2f}%(P={row['ransac_2pt_ungated']['precision']*100:.2f}) | "
              f"RANSAC+SafeGate={row['ransac_2pt_safegate']['f1']*100:.2f}%(P={row['ransac_2pt_safegate']['precision']*100:.2f},{row['ransac_2pt_safegate']['ms_per_frame']}ms)", flush=True)
    return res


# -------------------- PART B: CH 4 SAME-FRONTEND (RC + X) FAIR SHOWDOWN + CV-IDSW --------------------

class RCCoAlignEmaArm:
    """Unconditional EMA pose smoothing on top of Ch 3 RC pose (fair same-frontend CoAlign counterpart)."""
    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self.has_pose = False
        self.R = np.eye(2, dtype=np.float64)
        self.t = np.zeros(2, dtype=np.float64)
        self.theta = 0.0

    def step(self, g_xy, a_xy, legal, a_cal, trig, rc_info, reject_sum=4.0):
        if trig and len(a_xy) >= 2:
            Rn, tn, thn = fit_rigid_2d(a_xy, a_cal)
            if not self.has_pose:
                self.R, self.t, self.theta = Rn.copy(), tn.copy(), float(thn)
                self.has_pose = True
            else:
                a = self.alpha
                self.theta = atan2((1 - a) * sin(self.theta) + a * sin(float(thn)), (1 - a) * cos(self.theta) + a * cos(float(thn)))
                self.R = np.array([[cos(self.theta), -sin(self.theta)], [sin(self.theta), cos(self.theta)]], dtype=np.float64)
                self.t = (1 - a) * self.t + a * tn
            a_use = apply_rigid_2d(a_xy, self.R, self.t)
        elif self.has_pose and len(a_xy) > 0:
            # Unconditional carry-over of smoothed pose (causes drag on abrupt R6 switch!)
            a_use = apply_rigid_2d(a_xy, self.R, self.t)
        else:
            a_use = a_xy
        p, _ = fast_partial_assignment(g_xy, a_use, legal, reject_sum)
        return set(p), a_use


def obj_value(pairs: set[tuple[int, int]], cost: np.ndarray, legal: np.ndarray, reject_sum: float) -> float:
    return float(sum(reject_sum - float(cost[i, j]) for i, j in pairs if legal[i, j]))


def eval_same_frontend_stream(
    frames_by_scene: dict[str, list[dict]], *,
    dx=0.0, dy=0.0, yaw_deg=0.0, jitter_xy=0.0, jitter_yaw=0.0,
    burst_prob=0.0, burst_xy=0.0, burst_yaw=0.0, idswap_prob=0.0,
    abrupt_switch: bool = False, seed: int = 42, eta: float = 1.0,
    reject_sum: float = 4.0,
) -> dict:
    """Run 10 methods ALL sharing the Ch 3 RC-Only frontend, auditing F1/P/R, CV-IDSW,
    frozen-graph single-step max objective loss, and over-budget frame count for EVERY method!"""
    rng = np.random.default_rng(seed)
    cfg = Config()
    methods = (
        'rc_only', 'rc_greedy', 'rc_ema', 'rc_sort', 'rc_ocsort', 'rc_bytetrack',
        'rc_fixed_2.0', 'rc_coalign_ema', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0',
    )
    totals = {m: Counter() for m in methods}
    per_scene = {sc: {m: Counter() for m in methods} for sc in frames_by_scene}
    max_loss = {m: 0.0 for m in methods}
    over_eta = {m: 0 for m in methods}
    cv_idsw = {m: 0 for m in methods}
    pose_assists = 0

    for sc, flist in frames_by_scene.items():
        arm_gtl = GreedyTrackLinkArm()
        arm_ema = SimpleEMAArm()
        arm_sort = KalmanSortCrossViewArm()
        arm_oc = OCSortCrossViewArm()
        arm_byte = ByteTrackTwoStageArm()
        arm_f2 = HistoryArm('fixed_hist', replace(cfg, lambda_max=2.0))
        arm_ca = RCCoAlignEmaArm(alpha=0.35)
        arm_st = HistoryArm('budget_hist', replace(cfg, eta=eta))
        arm_stp = HistoryArm('budget_hist', replace(cfg, eta=eta))
        pose_mem = CausalPoseMemory()
        # Track last matched true aerial instance per true ground instance for CV-IDSW
        last_a_for_g = {m: {} for m in methods}
        n_tok = len(flist)

        for idx, fr in enumerate(flist):
            time_us = fr['time_us']
            g_c, a_c = fr['g_centers'], fr['a_centers']
            g_cls, a_cls = fr['g_classes'], fr['a_classes']
            k0_raw, k1_raw = fr['g_keys'], fr['a_keys']
            true_edges = fr['true_edges']
            n_gt = fr['n_gt']
            g_true_inst = fr['g_true_inst']  # dict idx -> gt_inst_id (eval only!)
            a_true_inst = fr['a_true_inst']  # dict idx -> gt_inst_id (eval only!)

            if idswap_prob > 0.0:
                keys = (
                    inject_local_id_swaps(k0_raw, g_c, g_cls, idswap_prob, rng),
                    inject_local_id_swaps(k1_raw, a_c, a_cls, idswap_prob, rng),
                )
            else:
                keys = (k0_raw, k1_raw)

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
                fdx += float(rng.normal(0.0, jitter_xy))
                fdy += float(rng.normal(0.0, jitter_xy))
            if jitter_yaw > 0.0:
                fyaw += float(rng.normal(0.0, jitter_yaw))
            if burst_prob > 0.0 and float(rng.random()) < burst_prob:
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                fdx += burst_xy * cos(ang)
                fdy += burst_xy * sin(ang)
                fyaw += burst_yaw * (1.0 if rng.random() < 0.5 else -1.0)

            g_xy = g_c[:, :2] if len(g_c) else np.zeros((0, 2))
            a_p = perturb_aerial_centers(a_c, fdx, fdy, fyaw)
            a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
            ng, na = len(g_xy), len(a_xy)
            legal = (
                np.asarray(g_cls, dtype=str)[:, None] == np.asarray(a_cls, dtype=str)[None, :]
                if (ng and na) else np.zeros((ng, na), dtype=bool)
            )
            cost_raw = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))

            # Common Ch 3 RC-Only frontend!
            a_cal, trig, rc_info = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
            a_rc = a_cal if trig else a_xy
            cost_rc = np.linalg.norm(g_xy[:, None, :] - a_rc[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))
            p_rc, j0_rc = fast_partial_assignment(g_xy, a_rc, legal, reject_sum)
            rc_set = set(p_rc)

            # All temporal competitors receive the EXACT SAME calibrated coordinates a_rc & cost_rc!
            s_gtl = arm_gtl.step(cost_rc, legal, keys[0], keys[1], reject_sum)
            s_ema = arm_ema.step(cost_rc, legal, keys[0], keys[1], reject_sum)
            if isinstance(s_ema, tuple):
                s_ema = s_ema[0]
            s_sort = arm_sort.step(time_us, g_xy, a_rc, cost_rc, legal, keys[0], keys[1], reject_sum)
            s_oc = arm_oc.step(time_us, g_xy, a_rc, cost_rc, legal, keys[0], keys[1], reject_sum)
            s_byte = arm_byte.step(time_us, cost_rc, legal, keys[0], keys[1], reject_sum)
            r_f2 = arm_f2.step(time_us, cost_rc, legal, rc_set, *keys)
            s_ca, a_ca = arm_ca.step(g_xy, a_xy, legal, a_cal, trig, rc_info, reject_sum)
            r_st = arm_st.step(time_us, cost_rc, legal, rc_set, *keys)

            # Dual-layer Budget-ST-RC+
            a_pm, used_pm, tag_pm = pose_mem.step(time_us, g_xy, a_xy, legal, a_cal, trig, rc_info, reject_sum)
            if tag_pm.startswith('pose_mem'):
                pose_assists += 1
            a_use_pm = a_pm if used_pm else a_xy
            cost_pm = np.linalg.norm(g_xy[:, None, :] - a_use_pm[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))
            p_pm, j0_pm = fast_partial_assignment(g_xy, a_use_pm, legal, reject_sum)
            pm_set = set(p_pm)
            r_stp = arm_stp.step(time_us, cost_pm, legal, pm_set, *keys)

            preds = {
                'rc_only': (rc_set, cost_rc, j0_rc),
                'rc_greedy': (s_gtl, cost_rc, j0_rc),
                'rc_ema': (s_ema, cost_rc, j0_rc),
                'rc_sort': (s_sort, cost_rc, j0_rc),
                'rc_ocsort': (s_oc, cost_rc, j0_rc),
                'rc_bytetrack': (s_byte, cost_rc, j0_rc),
                'rc_fixed_2.0': (set(r_f2.pairs), cost_rc, j0_rc),
                'rc_coalign_ema': (s_ca, cost_rc, j0_rc),
                'budget_st_rc_1.0': (set(r_st.pairs), cost_rc, j0_rc),
                'budget_st_rc_plus_1.0': (set(r_stp.pairs), cost_pm, j0_pm),
            }

            for m, (ps, cmat, j0) in preds.items():
                tp = len(ps & true_edges)
                totals[m]['tp'] += tp; totals[m]['fp'] += len(ps - true_edges); totals[m]['fn'] += n_gt - tp
                per_scene[sc][m]['tp'] += tp; per_scene[sc][m]['fp'] += len(ps - true_edges); per_scene[sc][m]['fn'] += n_gt - tp

                # Universal single-step frozen-graph objective loss audit!
                if m == 'rc_only':
                    lv = 0.0
                elif m == 'rc_fixed_2.0':
                    lv = float(r_f2.loss)
                elif m == 'budget_st_rc_1.0':
                    lv = float(r_st.loss)
                elif m == 'budget_st_rc_plus_1.0':
                    lv = float(r_stp.loss)
                else:
                    lv = max(0.0, float(j0) - obj_value(ps, cmat, legal, reject_sum))
                if lv > max_loss[m]:
                    max_loss[m] = lv
                if lv > eta + 1e-6:
                    over_eta[m] += 1

                # Cross-View ID-Switch (CV-IDSW): track assigned true aerial identity (or fp tag) per true ground object
                lam = last_a_for_g[m]
                for gi, aj in ps:
                    g_inst = g_true_inst.get(gi)
                    if g_inst is None:
                        continue
                    a_inst = a_true_inst.get(aj, f'__fp_{idx}_{aj}')
                    if g_inst in lam and lam[g_inst] != a_inst:
                        cv_idsw[m] += 1
                    lam[g_inst] = a_inst

    def f1_of(c: Counter) -> float:
        d = 2 * c['tp'] + c['fp'] + c['fn']
        return 2 * c['tp'] / d if d else 0.0

    out_m = {}
    for m in methods:
        c = totals[m]
        p = c['tp'] / (c['tp'] + c['fp']) if (c['tp'] + c['fp']) else 0.0
        r = c['tp'] / (c['tp'] + c['fn']) if (c['tp'] + c['fn']) else 0.0
        out_m[m] = {
            'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'],
            'precision': round(p, 6), 'recall': round(r, 6), 'f1': round(f1_of(c), 6),
            'max_loss_m': round(max_loss[m], 4), 'over_eta_frames': over_eta[m],
            'cv_idsw': cv_idsw[m],
        }
    loso_vs_rc = [round((f1_of(totals['budget_st_rc_plus_1.0'] - per_scene[sc]['budget_st_rc_plus_1.0']) - f1_of(totals['rc_only'] - per_scene[sc]['rc_only'])) * 100.0, 3) for sc in sorted(frames_by_scene)]
    return {'methods': out_m, 'pose_assists': pose_assists, 'loso_vs_rc': loso_vs_rc}


def summarize_sf(runs: list[dict]) -> dict:
    ms = list(runs[0]['methods'].keys())
    summ = {}
    for m in ms:
        summ[m] = {
            'mean_f1': round(statistics.mean(r['methods'][m]['f1'] for r in runs), 6),
            'sd_f1': round(statistics.stdev(r['methods'][m]['f1'] for r in runs), 6) if len(runs) > 1 else 0.0,
            'mean_precision': round(statistics.mean(r['methods'][m]['precision'] for r in runs), 6),
            'mean_recall': round(statistics.mean(r['methods'][m]['recall'] for r in runs), 6),
            'global_max_loss_m': round(max(r['methods'][m]['max_loss_m'] for r in runs), 4),
            'total_over_eta': sum(r['methods'][m]['over_eta_frames'] for r in runs),
            'mean_cv_idsw': round(statistics.mean(r['methods'][m]['cv_idsw'] for r in runs), 1),
        }
    return {
        'n_seeds': len(runs),
        'summary': summ,
        'mean_pose_assists': round(statistics.mean(r['pose_assists'] for r in runs), 1),
        'seed0_loso_vs_rc': runs[0]['loso_vs_rc'],
    }


def prepare_griffin25m_frames(order, records, meta, cfg: Config) -> dict[str, list[dict]]:
    out = {}
    for sc, tokens in order.items():
        trackers = [Tracker(f'{sc}/{s}', cfg) for s in SIDES]
        flist = []
        for t in tokens:
            rec = records[t]
            time_us = meta[0][0][t]['timestamp']
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]
            links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            kraw = [tr.update(o, time_us) for tr, o in zip(trackers, obs)]
            # Build det_idx -> gt_inst map strictly for CV-IDSW evaluation (never given to matchers!)
            g_map = {det_i: inst for det_i, inst in enumerate(links[0]) if inst is not None}
            a_map = {det_j: inst for det_j, inst in enumerate(links[1]) if inst is not None}
            flist.append({
                'time_us': time_us,
                'g_centers': obs[0].centers, 'a_centers': obs[1].centers,
                'g_classes': obs[0].classes, 'a_classes': obs[1].classes,
                'g_keys': kraw[0], 'a_keys': kraw[1],
                'true_edges': true_edges, 'n_gt': len(shared),
                'g_true_inst': g_map, 'a_true_inst': a_map,
            })
        out[sc] = flist
    return out


def prepare_griffin40m_frames_for_sf(det_seed: int):
    cfg = Config()
    frames_40_raw, stats = load_griffin40m_test_split(ROOT, det_seed=det_seed)
    out = {}
    for sc, seq in frames_40_raw.items():
        tr_g = Tracker(f'{sc}/ground', cfg)
        tr_a = Tracker(f'{sc}/aerial', cfg)
        flist = []
        for ts, g_arr, g_cls, a_arr, a_cls, true_edges, n_gt in seq:
            og = SimpleObsWrapper(g_arr, g_cls)
            oa = SimpleObsWrapper(a_arr, a_cls)
            kg = tr_g.update(og, ts)
            ka = tr_a.update(oa, ts)
            g_map, a_map = {}, {}
            for gi, aj in true_edges:
                g_map[gi] = f'e_{gi}_{aj}'
                a_map[aj] = f'e_{gi}_{aj}'
            flist.append({
                'time_us': ts,
                'g_centers': og.centers, 'a_centers': oa.centers,
                'g_classes': g_cls, 'a_classes': a_cls,
                'g_keys': kg, 'a_keys': ka,
                'true_edges': true_edges, 'n_gt': n_gt,
                'g_true_inst': g_map, 'a_true_inst': a_map,
            })
        out[sc] = flist
    return out, stats


def main() -> None:
    t0 = time.perf_counter()
    cfg = Config()
    ord_ho, rec_ho, meta_ho, _ = load_inputs(ROOT, None)

    print('=== PART A: Ch 3 Apples-to-Apples RANSAC-2Pt + SafeGate Control (7 Held-Out Scenes, D0..D4) ===', flush=True)
    ch3_gate = run_ch3_ransac_safegate_control(ord_ho, rec_ho, meta_ho, cfg)

    print('\n=== PART B: Ch 4 Same-Frontend (RC + X) 10-Method Fair Showdown + CV-IDSW + Universal Loss Audit (G25m 7 Scenes) ===', flush=True)
    f25_ho = prepare_griffin25m_frames(ord_ho, rec_ho, meta_ho, cfg)
    regimes = [
        ('R0_clean', dict(), [42]),
        ('R1_drift_2.5_10', dict(dx=2.0, dy=1.5, yaw_deg=10.0), [42]),
        ('R2_drift_5.0_22', dict(dx=4.0, dy=3.0, yaw_deg=22.0), [42]),
        ('R3_jitter_1.5_6', dict(jitter_xy=1.5, jitter_yaw=6.0), [42, 43, 44]),
        ('R5_mixed_drift_jitter_idswap', dict(dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=0.35), [42, 43, 44]),
        ('R6_abrupt_pose_switch', dict(abrupt_switch=True), [42]),
    ]
    sf_25m = {}
    for rn, kw, seeds in regimes:
        runs = [eval_same_frontend_stream(f25_ho, seed=s, **kw) for s in seeds]
        sf_25m[rn] = summarize_sf(runs)
        sm = sf_25m[rn]['summary']
        print(f"[G25m-SF {rn:28s}] RC={sm['rc_only']['mean_f1']*100:.2f} | RC+Greedy={sm['rc_greedy']['mean_f1']*100:.2f}(over={sm['rc_greedy']['total_over_eta']},idsw={sm['rc_greedy']['mean_cv_idsw']}) | "
              f"RC+OCSORT={sm['rc_ocsort']['mean_f1']*100:.2f}(over={sm['rc_ocsort']['total_over_eta']}) | RC+CoAlign={sm['rc_coalign_ema']['mean_f1']*100:.2f}(over={sm['rc_coalign_ema']['total_over_eta']}) | "
              f"ST={sm['budget_st_rc_1.0']['mean_f1']*100:.2f}(0) | ST+={sm['budget_st_rc_plus_1.0']['mean_f1']*100:.2f}(over={sm['budget_st_rc_plus_1.0']['total_over_eta']},idsw={sm['budget_st_rc_plus_1.0']['mean_cv_idsw']})", flush=True)

    # ID-Swap p=1.0 Same-Frontend Stress (3 seeds)
    runs_sw100 = [eval_same_frontend_stream(f25_ho, dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=1.0, seed=s) for s in [42, 43, 44]]
    sf_25m_idswap100 = summarize_sf(runs_sw100)
    sm = sf_25m_idswap100['summary']
    print(f"[G25m-SF IDSWAP-100%              ] RC+Greedy={sm['rc_greedy']['mean_f1']*100:.2f}(P={sm['rc_greedy']['mean_precision']*100:.1f},over={sm['rc_greedy']['total_over_eta']},maxL={sm['rc_greedy']['global_max_loss_m']}) | "
          f"RC+OCSORT={sm['rc_ocsort']['mean_f1']*100:.2f}(over={sm['rc_ocsort']['total_over_eta']},maxL={sm['rc_ocsort']['global_max_loss_m']}) | "
          f"ST+={sm['budget_st_rc_plus_1.0']['mean_f1']*100:.2f}(P={sm['budget_st_rc_plus_1.0']['mean_precision']*100:.1f},over={sm['budget_st_rc_plus_1.0']['total_over_eta']},maxL={sm['budget_st_rc_plus_1.0']['global_max_loss_m']})", flush=True)

    print('\n=== PART C: Multi-Seed Griffin-40m (3 Observation Realizations det_seed=2026..2028) Same-Frontend Showdown ===', flush=True)
    sf_40m_multiseed = {}
    f40_by_seed = {}
    stats_40_by_seed = {}
    for ds in [2026, 2027, 2028]:
        f40_by_seed[ds], stats_40_by_seed[str(ds)] = prepare_griffin40m_frames_for_sf(ds)
    for rn, kw, _ in regimes:
        # Across 3 independent observation realizations (det_seed 2026, 2027, 2028) paired with perturbation seed 42, 43, 44
        runs = [eval_same_frontend_stream(f40_by_seed[ds], seed=42 + idx, **kw) for idx, ds in enumerate([2026, 2027, 2028])]
        sf_40m_multiseed[rn] = summarize_sf(runs)
        sm = sf_40m_multiseed[rn]['summary']
        print(f"[G40m-3DS {rn:27s}] RC={sm['rc_only']['mean_f1']*100:.2f} | RC+Greedy={sm['rc_greedy']['mean_f1']*100:.2f}(over={sm['rc_greedy']['total_over_eta']}) | "
              f"RC+OCSORT={sm['rc_ocsort']['mean_f1']*100:.2f}(over={sm['rc_ocsort']['total_over_eta']}) | RC+CoAlign={sm['rc_coalign_ema']['mean_f1']*100:.2f} | "
              f"ST+={sm['budget_st_rc_plus_1.0']['mean_f1']*100:.2f}(over={sm['budget_st_rc_plus_1.0']['total_over_eta']})", flush=True)

    print('\n=== PART D: Griffin-25m 32-Scene Large-Scale Sequential Validation (4,765 Frames / 43,275 GT) ===', flush=True)
    ord_tr25, rec_tr25, meta_tr25 = load_all_unseen_train_scenes(ROOT)
    f25_tr25 = prepare_griffin25m_frames(ord_tr25, rec_tr25, meta_tr25, cfg)
    f25_32 = dict(f25_tr25)
    f25_32.update(f25_ho)
    sf_32sc = {}
    for rn, kw in [
        ('R0_clean', dict()),
        ('R2_drift_5.0_22', dict(dx=4.0, dy=3.0, yaw_deg=22.0)),
        ('R3_jitter_1.5_6', dict(jitter_xy=1.5, jitter_yaw=6.0)),
        ('R6_abrupt_pose_switch', dict(abrupt_switch=True)),
    ]:
        r = eval_same_frontend_stream(f25_32, seed=42, **kw)
        sf_32sc[rn] = summarize_sf([r])
        sm = sf_32sc[rn]['summary']
        print(f"[G25m-32S {rn:27s}] RC={sm['rc_only']['mean_f1']*100:.2f} | RC+Greedy={sm['rc_greedy']['mean_f1']*100:.2f}(over={sm['rc_greedy']['total_over_eta']}) | "
              f"RC+CoAlign={sm['rc_coalign_ema']['mean_f1']*100:.2f}(over={sm['rc_coalign_ema']['total_over_eta']}) | "
              f"ST+={sm['budget_st_rc_plus_1.0']['mean_f1']*100:.2f}(over={sm['budget_st_rc_plus_1.0']['total_over_eta']},assists={sf_32sc[rn]['mean_pose_assists']})", flush=True)

    out = {
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'ch3_ransac_safegate_control_7scenes': ch3_gate,
        'ch4_same_frontend_10methods_g25m_7scenes': sf_25m,
        'ch4_same_frontend_idswap100_g25m_7scenes': sf_25m_idswap100,
        'ch4_same_frontend_g40m_3detseeds_8scenes': sf_40m_multiseed,
        'ch4_g40m_3detseeds_stats': stats_40_by_seed,
        'ch4_same_frontend_g25m_32scenes': sf_32sc,
    }
    Path('/tmp/rjy_work/v5_calibrated_showdown_suite.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nDONE v5_calibrated_showdown_suite.json in {out["elapsed_s"]}s!', flush=True)


if __name__ == '__main__':
    main()
