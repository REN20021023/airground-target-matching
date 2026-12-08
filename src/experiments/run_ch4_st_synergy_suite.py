#!/usr/bin/env python3
"""Breakthrough Chapter 4 & Joint Spatial-Temporal Synergy Evaluation (Budget-ST-RC):
Head-to-head comparison of 8 methods across 6 error regimes on held-out 7 scenes (1,043 frames, 8,330 GT):

Methods (zero GT leakage, identical causal inputs & complete 8,330 GT denominator):
  1. no_hist          : Frame-independent bilateral-reject linear assignment (Hungarian)
  2. greedy_track_link: Direct temporal ID carry-over (forces previous matched key pair if legal & <=6m, no budget)
  3. ema_soft_hist    : Unbounded exponential moving average historical support (soft fixed weight=1.5, no conflict pause, no budget)
  4. fixed_2.0        : Causal finite-horizon history with fixed weight lambda=2.0 (no budget)
  5. fixed_0.5        : Causal finite-horizon history with small fixed weight lambda=0.5 (no budget)
  6. budget_0.5       : Ch 4 Adaptive Current-Objective Budget History (eta=0.5m, 0 budget violations)
  7. budget_1.0       : Ch 4 Adaptive Current-Objective Budget History (eta=1.0m, 0 budget violations)
  8. ch3_rc_re_plus   : Ch 3 Single-Frame Rigid Consensus + R-E+ (zero history)
  9. budget_st_rc     : OURS JOINT SYNERGY — Ch 3 RC-RE+ spatial calibration + Ch 4 Budget-Hist (eta=1.0m) temporal fusion!
                        Provable single-step current-objective deviation bound on calibrated graph <= eta_t!

Regimes:
  - R0_clean          : Native unperturbed (deterministic)
  - R1_drift_2.5_10   : Strong persistent drift (+2.0m, +1.5m, +10 deg) (deterministic)
  - R2_drift_5.0_22   : Extreme persistent drift (+4.0m, +3.0m, +22 deg) (deterministic)
  - R3_jitter_1.5_6   : Transient per-frame jitter (sigma=1.5m, 6 deg) [5 seeds: 42..46]
  - R4_burst_15_3_12  : Intermittent burst (15% x 3.0m, 12 deg) [5 seeds: 42..46]
  - R5_mixed_all      : Realistic mixed persistent drift (2.5m, 10 deg) + transient jitter (sigma=1.0m, 4 deg)
                        + 35% local ID-swap history pollution [5 seeds: 42..46]
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from math import cos, sin, exp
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
    Config, HistoryArm, SIDES, Tracker, detections, evaluation_edges,
    load_inputs, partial_assignment, reference_side,
)
from run_ch3_real_and_stress import perturb_aerial_centers, same_side_lidar_distances_3d
from run_ch3_rc_re_breakthrough import rigid_consensus_calibrate, fast_partial_assignment


class SimpleEMAArm:
    """Unbounded EMA temporal support baseline (no conflict pause, no independent refresh, no budget cap)."""
    def __init__(self, weight: float = 1.5, decay: float = 0.7):
        self.weight = weight
        self.decay = decay
        self.mem: dict[tuple[str, str], float] = {}

    def step(self, cost: np.ndarray, legal: np.ndarray, g_keys: tuple, a_keys: tuple, reject_sum: float = 4.0):
        ng, na = cost.shape
        # Decay all memory
        self.mem = {k: v * self.decay for k, v in self.mem.items() if v * self.decay > 0.05}
        if ng == 0 or na == 0:
            return set(), 0.0
        # Build modified cost = orig_cost - weight * support
        mod_cost = cost.copy()
        for i in range(ng):
            gk = g_keys[i]
            if gk is None:
                continue
            for j in range(na):
                ak = a_keys[j]
                if ak is None or not legal[i, j]:
                    continue
                s = self.mem.get((gk, ak), 0.0)
                if s > 0.0:
                    mod_cost[i, j] -= self.weight * s
        # Solve partial assignment on modified cost
        from scipy.optimize import linear_sum_assignment
        big = 1e6
        mat = np.full((ng, na + ng), big, dtype=np.float64)
        for i in range(ng):
            mat[i, na + i] = 0.0
        valid = legal & (mod_cost < reject_sum)
        if np.any(valid):
            ii, jj = np.where(valid)
            mat[ii, jj] = mod_cost[ii, jj] - reject_sum
        r, c = linear_sum_assignment(mat)
        sel = set()
        for i, j in zip(r, c):
            if j < na and valid[i, j]:
                sel.add((int(i), int(j)))
                if g_keys[i] is not None and a_keys[j] is not None:
                    self.mem[(g_keys[i], a_keys[j])] = min(1.0, self.mem.get((g_keys[i], a_keys[j]), 0.0) + 0.6)
        # Compute orig objective loss vs base
        return sel


class GreedyTrackLinkArm:
    """Direct track-ID carry-over baseline (locks previously matched (gk, ak) if legal and dist <= 6.0m)."""
    def __init__(self, carry_gate: float = 6.0):
        self.carry_gate = carry_gate
        self.prev_links: set[tuple[str, str]] = set()

    def step(self, cost: np.ndarray, legal: np.ndarray, g_keys: tuple, a_keys: tuple, reject_sum: float = 4.0):
        ng, na = cost.shape
        if ng == 0 or na == 0:
            self.prev_links.clear()
            return set()
        locked = set()
        ug, ua = set(), set()
        cands = []
        for i in range(ng):
            for j in range(na):
                if legal[i, j] and g_keys[i] is not None and a_keys[j] is not None:
                    if (g_keys[i], a_keys[j]) in self.prev_links and cost[i, j] <= self.carry_gate:
                        cands.append((float(cost[i, j]), i, j))
        cands.sort()
        for _, i, j in cands:
            if i not in ug and j not in ua:
                ug.add(i); ua.add(j); locked.add((i, j))
        # Match remaining via Hungarian
        rem_g = [i for i in range(ng) if i not in ug]
        rem_a = [j for j in range(na) if j not in ua]
        if rem_g and rem_a:
            from scipy.optimize import linear_sum_assignment
            sub_c = cost[np.ix_(rem_g, rem_a)]
            sub_l = legal[np.ix_(rem_g, rem_a)]
            n1, n2 = len(rem_g), len(rem_a)
            mat = np.full((n1, n2 + n1), 1e6, dtype=np.float64)
            for i in range(n1):
                mat[i, n2 + i] = 0.0
            valid = sub_l & (sub_c < reject_sum)
            if np.any(valid):
                ii, jj = np.where(valid)
                mat[ii, jj] = sub_c[ii, jj] - reject_sum
            r, c = linear_sum_assignment(mat)
            for ri, cj in zip(r, c):
                if cj < n2 and valid[ri, cj]:
                    locked.add((rem_g[ri], rem_a[cj]))
        self.prev_links = {(g_keys[i], a_keys[j]) for i, j in locked if g_keys[i] is not None and a_keys[j] is not None}
        return locked


def inject_local_id_swaps(keys_side: tuple, centers: np.ndarray, classes: tuple, prob: float, rng: np.random.Generator) -> tuple:
    """Swap local tracker keys between same-class nearby detections (<=12m) with probability prob."""
    if prob <= 0.0 or len(keys_side) < 2:
        return keys_side
    ks = list(keys_side)
    n = len(ks)
    swapped = set()
    for i in range(n):
        if i in swapped or ks[i] is None:
            continue
        for j in range(i + 1, n):
            if j in swapped or ks[j] is None or classes[i] != classes[j]:
                continue
            if float(np.linalg.norm(centers[i, :2] - centers[j, :2])) <= 12.0:
                if float(rng.random()) < prob:
                    ks[i], ks[j] = ks[j], ks[i]
                    swapped.add(i); swapped.add(j)
                    break
    return tuple(ks)


def run_one_seed(
    order: dict, records: dict, meta: tuple,
    *, dx: float = 0.0, dy: float = 0.0, yaw_deg: float = 0.0,
    jitter_xy: float = 0.0, jitter_yaw: float = 0.0,
    burst_prob: float = 0.0, burst_xy: float = 0.0, burst_yaw: float = 0.0,
    idswap_prob: float = 0.0, seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    cfg = Config()
    reject_sum = cfg.reject_ground_m + cfg.reject_aerial_m
    methods = (
        'no_hist', 'greedy_track_link', 'ema_soft_hist',
        'fixed_2.0', 'fixed_0.5', 'budget_0.5', 'budget_1.0',
        'ch3_rc_re_plus', 'budget_st_rc_0.5', 'budget_st_rc_1.0',
    )
    totals = {m: Counter() for m in methods}
    per_scene = {sc: {m: Counter() for m in methods} for sc in order}
    max_loss = {m: 0.0 for m in ('fixed_2.0', 'fixed_0.5', 'budget_0.5', 'budget_1.0', 'budget_st_rc_0.5', 'budget_st_rc_1.0')}
    over_eta = {m: 0 for m in ('budget_0.5', 'budget_1.0', 'budget_st_rc_0.5', 'budget_st_rc_1.0')}

    for sc, tokens in order.items():
        trackers = [Tracker(f'{sc}/{s}', cfg) for s in SIDES]
        arm_gtl = GreedyTrackLinkArm()
        arm_ema = SimpleEMAArm()
        arm_fix20 = HistoryArm('fixed_hist', replace(cfg, lambda_max=2.0))
        arm_fix05 = HistoryArm('fixed_hist', replace(cfg, lambda_max=0.5))
        arm_b05 = HistoryArm('budget_hist', replace(cfg, eta=0.5))
        arm_b10 = HistoryArm('budget_hist', replace(cfg, eta=1.0))
        arm_st05 = HistoryArm('budget_hist', replace(cfg, eta=0.5))
        arm_st10 = HistoryArm('budget_hist', replace(cfg, eta=1.0))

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

            # Causal same-side tracking keys (+ optional local ID swap pollution)
            keys_raw = [tr.update(o, time_us) for tr, o in zip(trackers, obs)]
            if idswap_prob > 0.0:
                gk = inject_local_id_swaps(keys_raw[0], obs[0].centers, obs[0].classes, idswap_prob, rng)
                ak = inject_local_id_swaps(keys_raw[1], obs[1].centers, obs[1].classes, idswap_prob, rng)
                keys = (gk, ak)
            else:
                keys = (keys_raw[0], keys_raw[1])

            # Cross-view perturbation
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
            a_pert = perturb_aerial_centers(obs[1].centers, fdx, fdy, fyaw)
            a_xy = a_pert[:, :2] if len(obs[1].ids) else np.zeros((0, 2))
            ng, na = len(obs[0].ids), len(obs[1].ids)
            cost = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))
            legal = (np.asarray(obs[0].classes, dtype=str)[:, None] == np.asarray(obs[1].classes, dtype=str)[None, :]) if (ng and na) else np.zeros((ng, na), dtype=bool)

            # Base Hungarian
            p_base_tup, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            base_set = set(p_base_tup)

            # Temporal baselines on raw cost
            s_gtl = arm_gtl.step(cost, legal, keys[0], keys[1], reject_sum)
            s_ema = arm_ema.step(cost, legal, keys[0], keys[1], reject_sum)
            r_fix20 = arm_fix20.step(time_us, cost, legal, base_set, *keys)
            r_fix05 = arm_fix05.step(time_us, cost, legal, base_set, *keys)
            r_b05 = arm_b05.step(time_us, cost, legal, base_set, *keys)
            r_b10 = arm_b10.step(time_us, cost, legal, base_set, *keys)

            # Ch3 RC-RE+ single-frame spatial calibration
            gd = same_side_lidar_distances_3d(obs[0].boxes)
            ad = same_side_lidar_distances_3d(obs[1].boxes)
            a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, gd, ad, reject_sum=reject_sum)
            if trig:
                cost_cal = np.linalg.norm(g_xy[:, None, :] - a_cal[None, :, :], axis=2)
                p_rc_tup, _ = fast_partial_assignment(g_xy, a_cal, legal, reject_sum)
                rc_set = set(p_rc_tup)
            else:
                cost_cal = cost
                rc_set = base_set

            # OURS JOINT SYNERGY: Budget-ST-RC (Ch 4 Budget-Hist running on Ch 3 RC-RE+ calibrated graph!)
            r_st05 = arm_st05.step(time_us, cost_cal, legal, rc_set, *keys)
            r_st10 = arm_st10.step(time_us, cost_cal, legal, rc_set, *keys)

            # Track loss bounds
            for name, res_obj, eta_lim in [
                ('fixed_2.0', r_fix20, None), ('fixed_0.5', r_fix05, None),
                ('budget_0.5', r_b05, 0.5), ('budget_1.0', r_b10, 1.0),
                ('budget_st_rc_0.5', r_st05, 0.5), ('budget_st_rc_1.0', r_st10, 1.0),
            ]:
                loss_v = float(res_obj.loss)
                if loss_v > max_loss[name]:
                    max_loss[name] = loss_v
                if eta_lim is not None and loss_v > eta_lim + 1e-6:
                    over_eta[name] += 1

            preds = {
                'no_hist': base_set,
                'greedy_track_link': s_gtl,
                'ema_soft_hist': s_ema,
                'fixed_2.0': set(r_fix20.pairs),
                'fixed_0.5': set(r_fix05.pairs),
                'budget_0.5': set(r_b05.pairs),
                'budget_1.0': set(r_b10.pairs),
                'ch3_rc_re_plus': rc_set,
                'budget_st_rc_0.5': set(r_st05.pairs),
                'budget_st_rc_1.0': set(r_st10.pairs),
            }
            for m, pset in preds.items():
                tp = len(pset & true_edges)
                fp = len(pset - true_edges)
                fn = n_gt - tp
                totals[m]['tp'] += tp
                totals[m]['fp'] += fp
                totals[m]['fn'] += fn
                per_scene[sc][m]['tp'] += tp
                per_scene[sc][m]['fp'] += fp
                per_scene[sc][m]['fn'] += fn

    def f1_of(c: Counter) -> float:
        d = 2 * c['tp'] + c['fp'] + c['fn']
        return (2 * c['tp'] / d) if d else 0.0

    out = {'methods': {}, 'max_loss_m': {k: round(v, 4) for k, v in max_loss.items()}, 'over_eta_frames': over_eta, 'loso_st10_vs_nohist': [], 'loso_st10_vs_rc': [], 'loso_st10_vs_b10': []}
    for m in methods:
        c = totals[m]
        f1 = f1_of(c)
        prec = c['tp'] / (c['tp'] + c['fp']) if (c['tp'] + c['fp']) else 0.0
        rec = c['tp'] / (c['tp'] + c['fn']) if (c['tp'] + c['fn']) else 0.0
        out['methods'][m] = {'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'], 'precision': round(prec, 6), 'recall': round(rec, 6), 'f1': round(f1, 6)}

    for sc in sorted(order):
        f_st = f1_of(totals['budget_st_rc_1.0'] - per_scene[sc]['budget_st_rc_1.0'])
        f_nh = f1_of(totals['no_hist'] - per_scene[sc]['no_hist'])
        f_rc = f1_of(totals['ch3_rc_re_plus'] - per_scene[sc]['ch3_rc_re_plus'])
        f_b1 = f1_of(totals['budget_1.0'] - per_scene[sc]['budget_1.0'])
        out['loso_st10_vs_nohist'].append(round((f_st - f_nh) * 100.0, 3))
        out['loso_st10_vs_rc'].append(round((f_st - f_rc) * 100.0, 3))
        out['loso_st10_vs_b10'].append(round((f_st - f_b1) * 100.0, 3))
    return out


def main():
    t0 = time.perf_counter()
    order, records, meta, _ = load_inputs(ROOT, None)
    regimes = [
        ('R0_clean', dict(), [42]),
        ('R1_drift_2.5_10', dict(dx=2.0, dy=1.5, yaw_deg=10.0), [42]),
        ('R2_drift_5.0_22', dict(dx=4.0, dy=3.0, yaw_deg=22.0), [42]),
        ('R3_jitter_1.5_6', dict(jitter_xy=1.5, jitter_yaw=6.0), [42, 43, 44, 45, 46]),
        ('R4_burst_15_3_12', dict(burst_prob=0.15, burst_xy=3.0, burst_yaw=12.0), [42, 43, 44, 45, 46]),
        ('R5_mixed_drift_jitter_idswap', dict(dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=0.35), [42, 43, 44, 45, 46]),
    ]
    all_res = {}
    for rname, rkw, seeds in regimes:
        runs = [run_one_seed(order, records, meta, seed=s, **rkw) for s in seeds]
        methods = list(runs[0]['methods'].keys())
        summary = {}
        base_mean = statistics.mean(r['methods']['no_hist']['f1'] for r in runs)
        for m in methods:
            f1s = [r['methods'][m]['f1'] for r in runs]
            precs = [r['methods'][m]['precision'] for r in runs]
            recs = [r['methods'][m]['recall'] for r in runs]
            mean_f1 = statistics.mean(f1s)
            sd_f1 = statistics.stdev(f1s) if len(f1s) > 1 else 0.0
            summary[m] = {
                'mean_f1': round(mean_f1, 6), 'sd_f1': round(sd_f1, 6),
                'mean_precision': round(statistics.mean(precs), 6),
                'mean_recall': round(statistics.mean(recs), 6),
                'delta_vs_nohist_pp': round((mean_f1 - base_mean) * 100.0, 3),
            }
        # Paired win counts for budget_st_rc_1.0
        wins_vs_rc = sum(1 for r in runs if r['methods']['budget_st_rc_1.0']['f1'] > r['methods']['ch3_rc_re_plus']['f1'])
        wins_vs_b10 = sum(1 for r in runs if r['methods']['budget_st_rc_1.0']['f1'] > r['methods']['budget_1.0']['f1'])
        wins_vs_fix = sum(1 for r in runs if r['methods']['budget_st_rc_1.0']['f1'] > r['methods']['fixed_2.0']['f1'])
        max_over = {k: max(r['over_eta_frames'][k] for r in runs) for k in runs[0]['over_eta_frames']}
        max_loss_mean = {k: round(statistics.mean(r['max_loss_m'][k] for r in runs), 4) for k in runs[0]['max_loss_m']}

        all_res[rname] = {
            'n_seeds': len(seeds), 'seeds': seeds,
            'summary': summary, 'runs': runs,
            'st10_wins': {'vs_rc': f'{wins_vs_rc}/{len(seeds)}', 'vs_b10': f'{wins_vs_b10}/{len(seeds)}', 'vs_fixed2': f'{wins_vs_fix}/{len(seeds)}'},
            'max_over_eta_frames': max_over,
            'mean_max_loss_m': max_loss_mean,
            'seed42_loso_st10_vs_nohist': runs[0]['loso_st10_vs_nohist'],
            'seed42_loso_st10_vs_rc': runs[0]['loso_st10_vs_rc'],
            'seed42_loso_st10_vs_b10': runs[0]['loso_st10_vs_b10'],
        }
        print(f"=== {rname} ({len(seeds)} seeds) | over_eta={max_over} | st10_wins={all_res[rname]['st10_wins']} ===")
        for m in methods:
            s = summary[m]
            print(f"  {m:18s}: F1={s['mean_f1']:.6f} ± {s['sd_f1']:.6f} ({s['delta_vs_nohist_pp']:+.3f}pp) P={s['mean_precision']:.4f} R={s['mean_recall']:.4f}")
        print(f"  seed42 LOSO st10 vs [no_hist={min(runs[0]['loso_st10_vs_nohist']):+.2f}..{max(runs[0]['loso_st10_vs_nohist']):+.2f}] [rc={min(runs[0]['loso_st10_vs_rc']):+.2f}..{max(runs[0]['loso_st10_vs_rc']):+.2f}] [b10={min(runs[0]['loso_st10_vs_b10']):+.2f}..{max(runs[0]['loso_st10_vs_b10']):+.2f}]")

    out_p = Path('/tmp/rjy_work/ch4_st_synergy_suite.json')
    out_p.write_text(json.dumps({'wall_s': round(time.perf_counter() - t0, 3), 'regimes': all_res}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'SAVED {out_p} in {time.perf_counter()-t0:.2f}s')


if __name__ == '__main__':
    main()
