#!/usr/bin/env python3
"""Chapter 4 v4.0 Breakthrough Suite: Dual-Layer Causal Spatiotemporal Synergy (Budget-ST-RC+).

Combines:
  Layer 1 (Macro-Level Causal Rigid-Pose Memory): Finite-horizon SE(2) pose memory smoothed ONLY
          from high-confidence single-frame rigid consensus (>=3 inliers, pw_res<=1.25m, expiry<=2.0s),
          gated on frame t by strict objective-gain & inlier verification — breaks the single-frame
          sparse-object visibility bottleneck (1–2 object frames) while auto-resetting on abrupt jumps!
  Layer 2 (Micro-Level Finite-Horizon Objective-Budgeted Edge History): Exact Proposition 4-1 &
          Corollary 4-2 zero-violation budgeted history (eta=1.0m) + conflict pause + independent
          consensus-only high-margin write-back!

Evaluates:
  1. 5-scene DEV validation (745 frames, 5,411 GT)
  2. 7-scene HELDOUT 7-regime benchmark (R0..R5 + R6_abrupt_pose_switch, 5 seeds on stochastic regimes)
  3. 4-arm Ch 4 component ablation (RC-Only vs +Budget-Edge vs +Pose-Mem vs Full Budget-ST-RC+)
  4. 0%–100% ID-swap stress sweep (6 pollution levels)
  5. Budget eta Pareto sweep (0.0 .. inf)
Zero GT leakage throughout.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from math import atan2, cos, degrees, fsum, sin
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
from run_ch3_real_and_stress import load_calib_inputs, perturb_aerial_centers
from run_ch3_rc_re_breakthrough import (
    apply_rigid_2d, fast_partial_assignment, fit_rigid_2d, rigid_consensus_calibrate,
)
from run_ch4_st_synergy_suite import (
    GreedyTrackLinkArm, SimpleEMAArm, inject_local_id_swaps,
)


def extract_se2_from_tf(a_raw: np.ndarray, a_cal: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    if len(a_raw) < 2:
        return None
    R, t, th = fit_rigid_2d(a_raw, a_cal)
    return R, t, th


class CausalPoseMemory:
    """Finite-horizon causal SE(2) rigid-pose memory with strict high-confidence write-back & safe gate."""

    def __init__(self, max_age_s: float = 2.0, ema_alpha: float = 0.35, min_write_inliers: int = 3):
        self.max_age_s = max_age_s
        self.ema_alpha = ema_alpha
        self.min_write_inliers = min_write_inliers
        self.R: np.ndarray | None = None
        self.t: np.ndarray | None = None
        self.theta: float = 0.0
        self.last_us: int | None = None

    def _eval_tf(self, g_xy: np.ndarray, a_raw: np.ndarray, a_tf: np.ndarray, legal: np.ndarray, reject_sum: float):
        pairs, obj = fast_partial_assignment(g_xy, a_tf, legal, reject_sum)
        if not pairs:
            return 0, 0.0, 99.0, 99.0, pairs
        dists = [float(np.linalg.norm(g_xy[i] - a_tf[j])) for i, j in pairs]
        inliers = [(pairs[k], dists[k]) for k in range(len(pairs)) if dists[k] <= 1.80]
        n_in = len(inliers)
        md = (fsum(d for _, d in inliers) / n_in) if n_in else (fsum(dists) / len(dists))
        pw = 0.0
        if n_in >= 2:
            g_d2 = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
            a_d2 = np.linalg.norm(a_raw[:, None, :] - a_raw[None, :, :], axis=2)
            res = []
            for a_i in range(n_in):
                (i, j), _ = inliers[a_i]
                for b_i in range(a_i + 1, n_in):
                    (k, l), _ = inliers[b_i]
                    res.append(abs(float(g_d2[i, k]) - float(a_d2[j, l])))
            pw = float(np.median(res)) if res else 99.0
        return n_in, obj, md, pw, pairs

    def step(
        self,
        time_us: int,
        g_xy: np.ndarray,
        a_xy: np.ndarray,
        legal: np.ndarray,
        a_rc_cal: np.ndarray,
        rc_trig: bool,
        rc_info: dict,
        reject_sum: float = 4.0,
    ) -> tuple[np.ndarray, bool, str]:
        """Return (a_out, used_tf, source_tag) strictly causally using only past memory + current frame."""
        ng, na = len(g_xy), len(a_xy)
        # Expire stale pose memory
        if self.last_us is not None and (time_us - self.last_us) > round(self.max_age_s * 1e6):
            self.R = self.t = None
            self.last_us = None

        has_mem = (self.R is not None and self.t is not None and ng >= 1 and na >= 1)
        a_out = a_rc_cal if rc_trig else a_xy
        used = rc_trig
        tag = 'single_rc' if rc_trig else 'identity'

        in0, obj0, md0, _, _ = self._eval_tf(g_xy, a_xy, a_xy, legal, reject_sum) if (ng and na) else (0, 0.0, 99.0, 99.0, ())
        in_rc, obj_rc, md_rc, pw_rc, _ = (
            self._eval_tf(g_xy, a_xy, a_rc_cal, legal, reject_sum) if rc_trig else (in0, obj0, md0, 99.0, ())
        )

        # Evaluate causal memorized pose hypothesis if available
        mem_accepted = False
        if has_mem:
            a_mem = apply_rigid_2d(a_xy, self.R, self.t)
            in_m, obj_m, md_m, pw_m, _ = self._eval_tf(g_xy, a_xy, a_mem, legal, reject_sum)
            # Check abrupt reset: if raw identity strongly beats memorized pose with >=3 inliers, expire memory!
            if not rc_trig and in0 >= 3 and obj0 >= obj_m + 1.0:
                self.R = self.t = None
                self.last_us = None
            else:
                pw_ok = (in_m == 1) or (pw_m <= 1.35)
                if not rc_trig:
                    # Assist sparse (1–2 obj) or gate-missed frames strictly when objective strictly improves!
                    if in_m >= 1 and in_m >= in0 and pw_ok and (
                        (in_m >= in0 + 1 and obj_m >= obj0 + 0.50)
                        or (in_m == in0 and obj_m >= obj0 + 0.65 and (md0 - md_m) >= 0.25)
                    ):
                        a_out = a_mem
                        used = True
                        tag = 'pose_mem_assist'
                        mem_accepted = True
                else:
                    # Even if single-frame RC triggered on a noisy 2-inlier frame, prefer pose_mem if strictly superior!
                    if rc_info.get('in_b', 0) < 3 and in_m >= in_rc and pw_ok and obj_m >= obj_rc + 0.40:
                        a_out = a_mem
                        used = True
                        tag = 'pose_mem_stabilize'
                        mem_accepted = True

        # Update pose memory ONLY from high-confidence single-frame RC consensus (>=3 inliers, clean pw_res, non-trivial shift)
        if rc_trig and not mem_accepted:
            in_b = int(rc_info.get('in_b', 0))
            pw_b = float(rc_info.get('pw_res', 99.0))
            sh_b = float(rc_info.get('shift_m', 0.0))
            yw_b = abs(float(rc_info.get('yaw_deg', 0.0)))
            if in_b >= self.min_write_inliers and pw_b <= 1.25 and (sh_b >= 0.55 or yw_b >= 2.0):
                se2 = extract_se2_from_tf(a_xy, a_rc_cal)
                if se2 is not None:
                    Rn, tn, thn = se2
                    if self.R is None:
                        self.R, self.t, self.theta = Rn, tn, thn
                    else:
                        # If pose jumped sharply (abrupt switch in R6!), reset instead of blending!
                        d_th = abs(degrees(atan2(sin(thn - self.theta), cos(thn - self.theta))))
                        d_t = float(np.linalg.norm(tn - self.t))
                        if d_th > 8.0 or d_t > 2.5:
                            self.R, self.t, self.theta = Rn, tn, thn
                        else:
                            a = self.ema_alpha
                            # Circular mean for angle + linear EMA for translation
                            c_avg = (1 - a) * cos(self.theta) + a * cos(thn)
                            s_avg = (1 - a) * sin(self.theta) + a * sin(thn)
                            self.theta = atan2(s_avg, c_avg)
                            self.R = np.array([[cos(self.theta), -sin(self.theta)], [sin(self.theta), cos(self.theta)]], dtype=np.float64)
                            self.t = (1 - a) * self.t + a * tn
                    self.last_us = time_us

        return a_out, used, tag


def run_regime_seed(
    order, records, meta, cfg: Config, *,
    dx=0.0, dy=0.0, yaw_deg=0.0, jitter_xy=0.0, jitter_yaw=0.0,
    burst_prob=0.0, burst_xy=0.0, burst_yaw=0.0, idswap_prob=0.0,
    abrupt_switch: bool = False, seed: int = 42, eta: float = 1.0,
):
    rng = np.random.default_rng(seed)
    reject_sum = cfg.reject_ground_m + cfg.reject_aerial_m
    methods = (
        'no_hist', 'greedy_track_link', 'ema_soft_hist', 'fixed_2.0', 'budget_1.0',
        'rc_only', 'budget_st_rc_1.0', 'pose_mem_only', 'budget_st_rc_plus_1.0',
    )
    totals = {m: Counter() for m in methods}
    per_scene = {sc: {m: Counter() for m in methods} for sc in order}
    max_loss = {m: 0.0 for m in ('fixed_2.0', 'budget_1.0', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0')}
    over_eta = {m: 0 for m in ('budget_1.0', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0')}
    pose_assists = 0

    for sc, tokens in order.items():
        trackers = [Tracker(f'{sc}/{s}', cfg) for s in SIDES]
        arm_gtl = GreedyTrackLinkArm()
        arm_ema = SimpleEMAArm()
        arm_f2 = HistoryArm('fixed_hist', replace(cfg, lambda_max=2.0))
        arm_b1 = HistoryArm('budget_hist', replace(cfg, eta=eta))
        arm_st1 = HistoryArm('budget_hist', replace(cfg, eta=eta))
        arm_stp1 = HistoryArm('budget_hist', replace(cfg, eta=eta))
        pose_mem = CausalPoseMemory()
        n_tok = len(tokens)

        for idx, t in enumerate(tokens):
            rec = records[t]
            time_us = meta[0][0][t]['timestamp']
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]
            links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            n_gt = len(shared)

            kraw = [tr.update(o, time_us) for tr, o in zip(trackers, obs)]
            if idswap_prob > 0.0:
                keys = (
                    inject_local_id_swaps(kraw[0], obs[0].centers, obs[0].classes, idswap_prob, rng),
                    inject_local_id_swaps(kraw[1], obs[1].centers, obs[1].classes, idswap_prob, rng),
                )
            else:
                keys = (kraw[0], kraw[1])

            # Cross-view perturbation (supports abrupt mid-scene switch in R6!)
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

            g_xy = obs[0].centers[:, :2] if len(obs[0].ids) else np.zeros((0, 2))
            a_p = perturb_aerial_centers(obs[1].centers, fdx, fdy, fyaw)
            a_xy = a_p[:, :2] if len(obs[1].ids) else np.zeros((0, 2))
            ng, na = len(obs[0].ids), len(obs[1].ids)
            cost = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))
            legal = (
                np.asarray(obs[0].classes, dtype=str)[:, None] == np.asarray(obs[1].classes, dtype=str)[None, :]
                if (ng and na) else np.zeros((ng, na), dtype=bool)
            )
            p0, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            bset = set(p0)

            s_gtl = arm_gtl.step(cost, legal, keys[0], keys[1], reject_sum)
            s_ema = arm_ema.step(cost, legal, keys[0], keys[1], reject_sum)
            r_f2 = arm_f2.step(time_us, cost, legal, bset, *keys)
            r_b1 = arm_b1.step(time_us, cost, legal, bset, *keys)

            # Single-frame Ch 3 RC calibration
            a_cal, trig, rc_info = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
            if trig:
                cost_rc = np.linalg.norm(g_xy[:, None, :] - a_cal[None, :, :], axis=2)
                p_rc, _ = fast_partial_assignment(g_xy, a_cal, legal, reject_sum)
                rc_set = set(p_rc)
            else:
                cost_rc, rc_set = cost, bset
            r_st1 = arm_st1.step(time_us, cost_rc, legal, rc_set, *keys)

            # Dual-Layer Ch 4 Causal Pose Memory + Budgeted Edge History (Budget-ST-RC+)
            a_pm, used_pm, tag_pm = pose_mem.step(time_us, g_xy, a_xy, legal, a_cal, trig, rc_info, reject_sum)
            if tag_pm.startswith('pose_mem'):
                pose_assists += 1
            if used_pm:
                cost_pm = np.linalg.norm(g_xy[:, None, :] - a_pm[None, :, :], axis=2)
                p_pm, _ = fast_partial_assignment(g_xy, a_pm, legal, reject_sum)
                pm_set = set(p_pm)
            else:
                cost_pm, pm_set = cost, bset
            r_stp1 = arm_stp1.step(time_us, cost_pm, legal, pm_set, *keys)

            for nm, robj, elim in [
                ('fixed_2.0', r_f2, None), ('budget_1.0', r_b1, eta),
                ('budget_st_rc_1.0', r_st1, eta), ('budget_st_rc_plus_1.0', r_stp1, eta),
            ]:
                lv = float(robj.loss)
                if lv > max_loss[nm]:
                    max_loss[nm] = lv
                if elim is not None and lv > elim + 1e-6:
                    over_eta[nm] += 1

            preds = {
                'no_hist': bset, 'greedy_track_link': s_gtl, 'ema_soft_hist': s_ema,
                'fixed_2.0': set(r_f2.pairs), 'budget_1.0': set(r_b1.pairs),
                'rc_only': rc_set, 'budget_st_rc_1.0': set(r_st1.pairs),
                'pose_mem_only': pm_set, 'budget_st_rc_plus_1.0': set(r_stp1.pairs),
            }
            for m, ps in preds.items():
                tp = len(ps & true_edges)
                totals[m]['tp'] += tp; totals[m]['fp'] += len(ps - true_edges); totals[m]['fn'] += n_gt - tp
                per_scene[sc][m]['tp'] += tp; per_scene[sc][m]['fp'] += len(ps - true_edges); per_scene[sc][m]['fn'] += n_gt - tp

    def f1_of(c: Counter) -> float:
        d = 2 * c['tp'] + c['fp'] + c['fn']
        return 2 * c['tp'] / d if d else 0.0

    res_m = {}
    for m in methods:
        c = totals[m]
        p = c['tp'] / (c['tp'] + c['fp']) if (c['tp'] + c['fp']) else 0.0
        r = c['tp'] / (c['tp'] + c['fn']) if (c['tp'] + c['fn']) else 0.0
        res_m[m] = {'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'], 'precision': round(p, 6), 'recall': round(r, 6), 'f1': round(f1_of(c), 6)}
    loso_vs_rc = [round((f1_of(totals['budget_st_rc_plus_1.0'] - per_scene[sc]['budget_st_rc_plus_1.0']) - f1_of(totals['rc_only'] - per_scene[sc]['rc_only'])) * 100.0, 3) for sc in sorted(order)]
    loso_vs_st = [round((f1_of(totals['budget_st_rc_plus_1.0'] - per_scene[sc]['budget_st_rc_plus_1.0']) - f1_of(totals['budget_st_rc_1.0'] - per_scene[sc]['budget_st_rc_1.0'])) * 100.0, 3) for sc in sorted(order)]
    return {'methods': res_m, 'max_loss_m': {k: round(v, 4) for k, v in max_loss.items()}, 'over_eta': over_eta, 'pose_assists': pose_assists, 'loso_vs_rc': loso_vs_rc, 'loso_vs_st': loso_vs_st}


def summarize_runs(runs: list[dict]) -> dict:
    methods = list(runs[0]['methods'].keys())
    summ = {}
    for m in methods:
        f1s = [r['methods'][m]['f1'] for r in runs]
        ps = [r['methods'][m]['precision'] for r in runs]
        rs = [r['methods'][m]['recall'] for r in runs]
        summ[m] = {
            'mean_f1': round(statistics.mean(f1s), 6),
            'sd_f1': round(statistics.stdev(f1s), 6) if len(f1s) > 1 else 0.0,
            'mean_precision': round(statistics.mean(ps), 6),
            'mean_recall': round(statistics.mean(rs), 6),
        }
    return {
        'n_seeds': len(runs),
        'summary': summ,
        'mean_max_loss_m': {k: round(statistics.mean(r['max_loss_m'][k] for r in runs), 4) for k in runs[0]['max_loss_m']},
        'global_max_loss_m': {k: round(max(r['max_loss_m'][k] for r in runs), 4) for k in runs[0]['max_loss_m']},
        'total_over_eta': {k: sum(r['over_eta'][k] for r in runs) for k in runs[0]['over_eta']},
        'mean_pose_assists': round(statistics.mean(r['pose_assists'] for r in runs), 1),
        'wins_stp_vs_rc': f"{sum(1 for r in runs if r['methods']['budget_st_rc_plus_1.0']['f1'] > r['methods']['rc_only']['f1'])}/{len(runs)}",
        'wins_stp_vs_st': f"{sum(1 for r in runs if r['methods']['budget_st_rc_plus_1.0']['f1'] > r['methods']['budget_st_rc_1.0']['f1'])}/{len(runs)}",
        'seed42_loso_vs_rc': runs[0]['loso_vs_rc'],
        'seed42_loso_vs_st': runs[0]['loso_vs_st'],
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = Config()

    # 1. DEV 5-scene check first (parameter verification)
    _, ord_dev, rec_dev, meta_dev = load_calib_inputs(ROOT, ROOT / 'experiments_real/ch3_relation/griffin25m_calib_roster.json')
    dev_res = {}
    for rn, kw in [
        ('R0_clean', dict()),
        ('R1_drift_2.5_10', dict(dx=2.0, dy=1.5, yaw_deg=10.0)),
        ('R2_drift_5.0_22', dict(dx=4.0, dy=3.0, yaw_deg=22.0)),
        ('R6_abrupt_switch', dict(abrupt_switch=True)),
    ]:
        r = run_regime_seed(ord_dev, rec_dev, meta_dev, cfg, seed=42, **kw)
        dev_res[rn] = summarize_runs([r])
        s = dev_res[rn]['summary']
        print(f'[DEV {rn}] RC={s["rc_only"]["mean_f1"]*100:.2f}% | ST={s["budget_st_rc_1.0"]["mean_f1"]*100:.2f}% | ST+={s["budget_st_rc_plus_1.0"]["mean_f1"]*100:.2f}% (assists={dev_res[rn]["mean_pose_assists"]}, over={dev_res[rn]["total_over_eta"]["budget_st_rc_plus_1.0"]})', flush=True)

    # 2. HELDOUT 7-scene 7-regime full benchmark
    ord_ho, rec_ho, meta_ho, _ = load_inputs(ROOT, None)
    regimes = [
        ('R0_clean', dict(), [42]),
        ('R1_drift_2.5_10', dict(dx=2.0, dy=1.5, yaw_deg=10.0), [42]),
        ('R2_drift_5.0_22', dict(dx=4.0, dy=3.0, yaw_deg=22.0), [42]),
        ('R3_jitter_1.5_6', dict(jitter_xy=1.5, jitter_yaw=6.0), [42, 43, 44, 45, 46]),
        ('R4_burst_15_3_12', dict(burst_prob=0.15, burst_xy=3.0, burst_yaw=12.0), [42, 43, 44, 45, 46]),
        ('R5_mixed_drift_jitter_idswap', dict(dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=0.35), [42, 43, 44, 45, 46]),
        ('R6_abrupt_pose_switch', dict(abrupt_switch=True), [42]),
    ]
    ho_regimes = {}
    for rn, kw, seeds in regimes:
        runs = [run_regime_seed(ord_ho, rec_ho, meta_ho, cfg, seed=s, **kw) for s in seeds]
        ho_regimes[rn] = summarize_runs(runs)
        s = ho_regimes[rn]['summary']
        d_rc = (s['budget_st_rc_plus_1.0']['mean_f1'] - s['rc_only']['mean_f1']) * 100.0
        print(f'[HELDOUT {rn}] NoHist={s["no_hist"]["mean_f1"]*100:.2f}% | RC={s["rc_only"]["mean_f1"]*100:.2f}% | ST={s["budget_st_rc_1.0"]["mean_f1"]*100:.2f}% | PoseOnly={s["pose_mem_only"]["mean_f1"]*100:.2f}% | ST+={s["budget_st_rc_plus_1.0"]["mean_f1"]*100:.2f}% ({d_rc:+.2f}pp vs RC, P={s["budget_st_rc_plus_1.0"]["mean_precision"]*100:.2f}%, over={ho_regimes[rn]["total_over_eta"]["budget_st_rc_plus_1.0"]}, loso={ho_regimes[rn]["seed42_loso_vs_rc"]})', flush=True)

    # 3. ID-Swap Pollution Sweep (0%, 15%, 35%, 50%, 75%, 100% under R5 drift+jitter, 3 seeds 42..44)
    idswap_sweep = {}
    for p_sw in [0.0, 0.15, 0.35, 0.50, 0.75, 1.00]:
        runs = [run_regime_seed(ord_ho, rec_ho, meta_ho, cfg, dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=p_sw, seed=s) for s in [42, 43, 44]]
        idswap_sweep[f'{int(p_sw*100)}pct'] = summarize_runs(runs)
        s = idswap_sweep[f'{int(p_sw*100)}pct']['summary']
        print(f'[IDSWAP {int(p_sw*100):3d}%] Greedy={s["greedy_track_link"]["mean_f1"]*100:.2f}%(P={s["greedy_track_link"]["mean_precision"]*100:.1f}) | ST+={s["budget_st_rc_plus_1.0"]["mean_f1"]*100:.2f}%(P={s["budget_st_rc_plus_1.0"]["mean_precision"]*100:.1f}) | over={idswap_sweep[f"{int(p_sw*100)}pct"]["total_over_eta"]["budget_st_rc_plus_1.0"]}', flush=True)

    # 4. Budget eta Pareto Sweep on R3_jitter (seed 42..44) & R5_mixed (seed 42..44)
    eta_sweep = {}
    for eta_v in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 99.0]:
        label = 'inf' if eta_v > 50 else str(eta_v)
        runs_r3 = [run_regime_seed(ord_ho, rec_ho, meta_ho, cfg, jitter_xy=1.5, jitter_yaw=6.0, seed=s, eta=eta_v) for s in [42, 43, 44]]
        runs_r5 = [run_regime_seed(ord_ho, rec_ho, meta_ho, cfg, dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=0.35, seed=s, eta=eta_v) for s in [42, 43, 44]]
        eta_sweep[label] = {'R3_jitter': summarize_runs(runs_r3), 'R5_mixed': summarize_runs(runs_r5)}
    print('[ETA SWEEP R3 Budget-1.0 / ST+]', {k: (round(v['R3_jitter']['summary']['budget_1.0']['mean_f1']*100, 2), v['R3_jitter']['global_max_loss_m']['budget_1.0'], round(v['R3_jitter']['summary']['budget_st_rc_plus_1.0']['mean_f1']*100, 2), v['R3_jitter']['global_max_loss_m']['budget_st_rc_plus_1.0']) for k, v in eta_sweep.items()}, flush=True)

    out = {
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'dev_5scenes': dev_res,
        'heldout_7scenes_regimes': ho_regimes,
        'idswap_pollution_sweep': idswap_sweep,
        'budget_eta_pareto_sweep': eta_sweep,
    }
    Path('/tmp/rjy_work/ch4_v4_breakthrough_suite.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'DONE ch4_v4_breakthrough_suite.json in {out["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
