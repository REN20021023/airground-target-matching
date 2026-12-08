#!/usr/bin/env python3
"""Multi-Dataset Module 2 (Ch 4) & Frontier Baseline Suite:
Runs 13 temporal & spatiotemporal cross-view alignment methods (including 4 adapted literature proxies) on BOTH:
  Dataset A: Griffin-25m CARLA-AirSim Camera 3D Predicted-Box Protocol (LiDAR coord convention;
             downstream 7 Held-Out Scenes, 1,043 frames, 8,330 shared GT)
  Dataset B: Griffin-40m Local Seed-45 Scene-Disjoint 8-Scene Split from official train
             (griffin_40m_scene_disjoint_v1; 1,100 frames, 8,753 shared GT; single-seed det_seed=2026
             annotation-driven visibility-conditioned synthetic observations, 29.27 / 7.79 = 3.76x det ratio)

13 Compared Methods (zero cross-view GT identity leakage into matchers, identical causal inputs & complete shared GT):
  1. no_hist              : Frame-independent bilateral-reject Hungarian [22]
  2. greedy_track_link    : Naive temporal ID carry-over
  3. ema_soft_hist        : Unbounded EMA historical support
  4. kalman_sort          : SORT-Proxy (adapted constant-velocity residual motion proxy, no KF covariance)
  5. ocsort_track         : OC-SORT-Proxy (adapted direction-consistency & history re-association proxy)
  6. bytetrack_2stage     : ByteTrack-Proxy (adapted two-stage geometric-cost cascade proxy)
  7. coalign_posesmooth   : CoAlign-Proxy (adapted local ICP + EMA pose smoothing proxy, not pose-graph opt)
  8. fixed_2.0            : Unbounded fixed-weight finite-horizon history (lambda=2.0)
  9. budget_0.5           : Ch 4 Tight-Budget History (eta=0.5m)
 10. budget_1.0           : Ch 4 Standard-Budget History (eta=1.0m)
 11. rc_only              : Ch 3 Stage 1-2 Single-Frame Rigid Consensus Calibration
 12. budget_st_rc_1.0     : Ch 3 + Ch 4 Single-Layer Budgeted Edge History (eta=1.0m)
 13. budget_st_rc_plus_1.0: OURS v4 Dual-Layer Causal Pose-Memory + Budgeted Edge History (eta=1.0m)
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
    apply_rigid_2d, fast_partial_assignment, fit_rigid_2d, match_point_icp,
    rigid_consensus_calibrate,
)
from run_ch4_st_synergy_suite import (
    GreedyTrackLinkArm, SimpleEMAArm, inject_local_id_swaps,
)
from run_ch4_v4_breakthrough_suite import CausalPoseMemory


# -------------------- 4 NEW FRONTIER TEMPORAL BASELINES --------------------

class KalmanSortCrossViewArm:
    """SORT-style (ICIP 2016) constant-velocity predicted cross-view offset tracking."""

    def __init__(self, bonus: float = 1.4, max_age_s: float = 1.0):
        self.bonus = bonus
        self.max_age_s = max_age_s
        # Maps (gk, ak) -> (last_offset_xy, last_vel_xy, last_time_us)
        self.tracks: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, int]] = {}

    def step(self, time_us: int, g_xy: np.ndarray, a_xy: np.ndarray, cost: np.ndarray, legal: np.ndarray,
             g_keys: tuple, a_keys: tuple, reject_sum: float = 4.0) -> set[tuple[int, int]]:
        ng, na = cost.shape
        if ng == 0 or na == 0:
            return set()
        # Predict expected cross-view residual via constant-velocity model
        adj_cost = cost.copy()
        for i, gk in enumerate(g_keys):
            if gk is None:
                continue
            for j, ak in enumerate(a_keys):
                if ak is None or not legal[i, j]:
                    continue
                st = self.tracks.get((gk, ak))
                if st is None:
                    continue
                off0, vel0, ts0 = st
                dt = (time_us - ts0) / 1e6
                if dt <= 0.0 or dt > self.max_age_s:
                    continue
                pred_off = off0 + vel0 * dt
                obs_off = g_xy[i] - a_xy[j]
                innov = float(np.linalg.norm(obs_off - pred_off))
                if innov <= 3.0:
                    adj_cost[i, j] -= self.bonus * max(0.0, 1.0 - innov / 3.0)
        # Solve partial assignment on adjusted cost
        p, _ = fast_partial_assignment_cost(adj_cost, legal, reject_sum)
        pset = set(p)
        # Update Kalman-like alpha-beta filter for matched key pairs
        new_tracks = {k: v for k, v in self.tracks.items() if (time_us - v[2]) <= round(self.max_age_s * 1e6)}
        for i, j in pset:
            gk, ak = g_keys[i], a_keys[j]
            if gk is None or ak is None:
                continue
            obs_off = g_xy[i] - a_xy[j]
            old = new_tracks.get((gk, ak))
            if old is not None and (time_us - old[2]) > 0:
                dt = (time_us - old[2]) / 1e6
                vel = 0.6 * old[1] + 0.4 * ((obs_off - old[0]) / max(dt, 0.05))
                off = 0.7 * obs_off + 0.3 * (old[0] + old[1] * dt)
            else:
                off = obs_off
                vel = np.zeros(2, dtype=np.float64)
            new_tracks[(gk, ak)] = (off, vel, time_us)
        self.tracks = new_tracks
        return pset


class OCSortCrossViewArm:
    """OC-SORT (CVPR 2023) Observation-Centric Momentum & Re-Observation cross-view association."""

    def __init__(self, vel_weight: float = 0.8, hist_bonus: float = 1.6, max_age_s: float = 1.2):
        self.vel_weight = vel_weight
        self.hist_bonus = hist_bonus
        self.max_age_s = max_age_s
        # Stores last 2 raw observations per local key to compute observation-centric velocity direction
        self.g_hist: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.a_hist: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.linked: dict[tuple[str, str], int] = {}

    def step(self, time_us: int, g_xy: np.ndarray, a_xy: np.ndarray, cost: np.ndarray, legal: np.ndarray,
             g_keys: tuple, a_keys: tuple, reject_sum: float = 4.0) -> set[tuple[int, int]]:
        ng, na = cost.shape
        if ng == 0 or na == 0:
            return set()
        # Compute observation-centric instantaneous velocity vectors on both sides
        g_vel = {}
        for i, gk in enumerate(g_keys):
            if gk is not None and gk in self.g_hist:
                pos0, _, ts0 = self.g_hist[gk]
                dt = (time_us - ts0) / 1e6
                if 0.01 < dt <= 1.0:
                    g_vel[i] = (g_xy[i] - pos0) / dt
        a_vel = {}
        for j, ak in enumerate(a_keys):
            if ak is not None and ak in self.a_hist:
                pos0, _, ts0 = self.a_hist[ak]
                dt = (time_us - ts0) / 1e6
                if 0.01 < dt <= 1.0:
                    a_vel[j] = (a_xy[j] - pos0) / dt

        adj_cost = cost.copy()
        for i in range(ng):
            gk = g_keys[i]
            for j in range(na):
                if not legal[i, j]:
                    continue
                ak = a_keys[j]
                # Velocity direction cosine bonus (OC-SORT OCM term)
                if i in g_vel and j in a_vel:
                    nvg, nva = float(np.linalg.norm(g_vel[i])), float(np.linalg.norm(a_vel[j]))
                    if nvg > 1.0 and nva > 1.0:
                        cos_sim = float(np.dot(g_vel[i], a_vel[j]) / (nvg * nva))
                        adj_cost[i, j] -= self.vel_weight * max(0.0, cos_sim)
                # Observation-centric re-link recovery bonus
                if gk is not None and ak is not None:
                    ts_l = self.linked.get((gk, ak))
                    if ts_l is not None and (time_us - ts_l) <= round(self.max_age_s * 1e6):
                        adj_cost[i, j] -= self.hist_bonus * np.exp(-(time_us - ts_l) / (1e6 * 0.6))

        p, _ = fast_partial_assignment_cost(adj_cost, legal, reject_sum)
        pset = set(p)
        # Update observation caches
        for i, gk in enumerate(g_keys):
            if gk is not None:
                self.g_hist[gk] = (g_xy[i].copy(), g_vel.get(i, np.zeros(2)), time_us)
        for j, ak in enumerate(a_keys):
            if ak is not None:
                self.a_hist[ak] = (a_xy[j].copy(), a_vel.get(j, np.zeros(2)), time_us)
        self.linked = {k: ts for k, ts in self.linked.items() if (time_us - ts) <= round(self.max_age_s * 1e6)}
        for i, j in pset:
            if g_keys[i] is not None and a_keys[j] is not None:
                self.linked[(g_keys[i], a_keys[j])] = time_us
        return pset


class ByteTrackTwoStageArm:
    """ByteTrack (ECCV 2022) Two-Stage Cascade Cross-View Association:
    Stage 1 matches high-confidence tight edges (<=2.2m) with tracked pairs;
    Stage 2 matches remaining unmatched detections using wider gate (<=4.0m) + temporal track prior."""

    def __init__(self, tight_gate: float = 2.2, max_age_s: float = 1.0):
        self.tight_gate = tight_gate
        self.max_age_s = max_age_s
        self.active: dict[tuple[str, str], int] = {}

    def step(self, time_us: int, cost: np.ndarray, legal: np.ndarray, g_keys: tuple, a_keys: tuple,
             reject_sum: float = 4.0) -> set[tuple[int, int]]:
        ng, na = cost.shape
        if ng == 0 or na == 0:
            return set()
        # Stage 1: Tight high-confidence match
        p1, _ = fast_partial_assignment_cost(cost, legal, self.tight_gate)
        used_g = {i for i, _ in p1}
        used_a = {j for _, j in p1}
        # Stage 2: Recover remaining unmatched pairs via relaxed gate + active track bonus
        rem_g = [i for i in range(ng) if i not in used_g]
        rem_a = [j for j in range(na) if j not in used_a]
        p2 = []
        if rem_g and rem_a:
            sub_c = cost[np.ix_(rem_g, rem_a)].copy()
            sub_l = legal[np.ix_(rem_g, rem_a)]
            for ri, gi in enumerate(rem_g):
                for rj, aj in enumerate(rem_a):
                    if sub_l[ri, rj] and g_keys[gi] is not None and a_keys[aj] is not None:
                        ts0 = self.active.get((g_keys[gi], a_keys[aj]))
                        if ts0 is not None and (time_us - ts0) <= round(self.max_age_s * 1e6):
                            sub_c[ri, rj] -= 1.5
            sub_p, _ = fast_partial_assignment_cost(sub_c, sub_l, reject_sum)
            p2 = [(rem_g[ri], rem_a[rj]) for ri, rj in sub_p]
        pset = set(p1) | set(p2)
        self.active = {k: ts for k, ts in self.active.items() if (time_us - ts) <= round(self.max_age_s * 1e6)}
        for i, j in pset:
            if g_keys[i] is not None and a_keys[j] is not None:
                self.active[(g_keys[i], a_keys[j])] = time_us
        return pset


class CoAlignPoseSmoothArm:
    """CoAlign-inspired (ICRA 2023) Temporal Sliding-Window ICP Pose-Graph Smoothing."""

    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha
        self.R = np.eye(2, dtype=np.float64)
        self.t = np.zeros(2, dtype=np.float64)
        self.theta = 0.0

    def step(self, g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray, reject_sum: float = 4.0) -> set[tuple[int, int]]:
        ng, na = len(g_xy), len(a_xy)
        if ng < 2 or na < 2:
            p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            return set(p)
        # Warm-start local ICP from smoothed previous pose (CoAlign temporal pose continuity!)
        a_init = apply_rigid_2d(a_xy, self.R, self.t)
        cur_a = a_init.copy()
        R_acc, t_acc = self.R.copy(), self.t.copy()
        for _ in range(6):
            p_loc, _ = fast_partial_assignment(g_xy, cur_a, legal, 10.0)
            if len(p_loc) < 2:
                break
            src = np.array([a_xy[j] for _, j in p_loc], dtype=np.float64)
            dst = np.array([g_xy[i] for i, _ in p_loc], dtype=np.float64)
            d_loc = np.array([float(np.linalg.norm(g_xy[i] - cur_a[j])) for i, j in p_loc], dtype=np.float64)
            w = 1.0 / (1.0 + (d_loc / 2.5) ** 2)
            Rn, tn, thn = fit_rigid_2d(src, dst, w)
            if abs(degrees(thn)) > 35.0 or float(np.linalg.norm(tn)) > 25.0:
                break
            R_acc, t_acc = Rn, tn
            cur_a = apply_rigid_2d(a_xy, R_acc, t_acc)
        # Smooth pose state
        th_new = atan2(R_acc[1, 0], R_acc[0, 0])
        a = self.alpha
        c_avg = (1 - a) * cos(self.theta) + a * cos(th_new)
        s_avg = (1 - a) * sin(self.theta) + a * sin(th_new)
        self.theta = atan2(s_avg, c_avg)
        self.R = np.array([[cos(self.theta), -sin(self.theta)], [sin(self.theta), cos(self.theta)]], dtype=np.float64)
        self.t = (1 - a) * self.t + a * t_acc
        p_f, _ = fast_partial_assignment(g_xy, cur_a, legal, reject_sum)
        return set(p_f)


def fast_partial_assignment_cost(cost: np.ndarray, legal: np.ndarray, reject_sum: float) -> tuple[tuple[tuple[int, int], ...], float]:
    from scipy.optimize import linear_sum_assignment
    ng, na = cost.shape
    if ng == 0 or na == 0:
        return (), 0.0
    gain = np.where(legal, reject_sum - cost, -1e6)
    pos = gain > 1e-9
    if not np.any(pos):
        return (), 0.0
    n = ng + na
    mat = np.zeros((n, n), dtype=np.float64)
    mat[:ng, :na] = np.where(pos, -gain, 1e6)
    ri, ci = linear_sum_assignment(mat)
    pairs, total = [], 0.0
    for r, c in zip(ri, ci):
        if r < ng and c < na and pos[r, c]:
            pairs.append((int(r), int(c)))
            total += float(gain[r, c])
    pairs.sort()
    return tuple(pairs), total


# -------------------- DATASET B LOADER: GRIFFIN-40M HIGH-ALTITUDE 8-TEST-SCENE SPLIT --------------------

def load_griffin40m_test_split(root: Path, det_seed: int = 2026):
    """Load local seed-45 scene-disjoint 8-scene Griffin-40m split from official train
    (griffin_40m_scene_disjoint_v1, 1,100 frames) and construct annotation-driven
    visibility-conditioned synthetic observations (single realization det_seed=2026;
    zero cross-view GT identity leakage into downstream matchers).

    Parametric visibility-conditioned observation stress settings (not fitted to 25m):
      - Ground center XY jitter: sigma = 0.25m (vis4) .. 0.55m (vis1); miss prob: 0.05 (vis4) .. 0.45 (vis1)
      - Aerial 40m center XY jitter: sigma = 0.35m (vis4) .. 0.75m (vis1); miss prob: 0.08 (vis4) .. 0.50 (vis1)
      - Unilateral false-positive clutter rate: ~8% ground, ~10% aerial
    All 13 compared methods receive the EXACT SAME synthetic noisy/occluded/cluttered 40m detection stream!
    """
    proto = json.loads((root / 'data/MAVREC_DATASETS/protocols/griffin_40m_scene_disjoint_v1.json').read_text())
    test_scenes = set(proto['scenes']['test'])
    n40 = root / 'datasets/griffin_50scenes_40m/griffin-nuscenes-full-retry-sceneinfos'

    def load_one_side(side_dir: str):
        base = n40 / side_dir / 'v1.0-trainval'
        cats = {c['token']: c['name'] for c in json.loads((base / 'category.json').read_text())}
        inst_cat = {it['token']: cats[it['category_token']] for it in json.loads((base / 'instance.json').read_text())}
        samples = {s['token']: s for s in json.loads((base / 'sample.json').read_text()) if s['scene_token'] in test_scenes}
        ann_by_s = defaultdict(list)
        for a in json.loads((base / 'sample_annotation.json').read_text()):
            st = a['sample_token']
            if st in samples:
                ann_by_s[st].append({
                    'inst': a['instance_token'],
                    'cls': inst_cat.get(a['instance_token'], 'car'),
                    'xyz': np.asarray(a['translation'], dtype=np.float64),
                    'vis': int(a.get('visibility_token', 'visibility_4').split('_')[-1]),
                })
        return samples, ann_by_s

    g_samps, g_anns = load_one_side('vehicle-side')
    d_samps, d_anns = load_one_side('drone-side')
    by_scene = defaultdict(list)
    for tok, s in g_samps.items():
        if tok in d_samps:
            by_scene[s['scene_token']].append((s['timestamp'], tok))
    order = {sc: [tok for _, tok in sorted(v)] for sc, v in sorted(by_scene.items())}

    # Pre-generate deterministic visibility-conditioned realistic 40m detections once (identical for all 13 methods!)
    rng = np.random.default_rng(det_seed)
    vis_miss_g = {1: 0.45, 2: 0.25, 3: 0.12, 4: 0.05}
    vis_miss_a = {1: 0.50, 2: 0.30, 3: 0.16, 4: 0.08}
    vis_sig_g = {1: 0.55, 2: 0.40, 3: 0.30, 4: 0.25}
    vis_sig_a = {1: 0.75, 2: 0.55, 3: 0.42, 4: 0.35}

    frames_by_scene = {}
    tot_frames, tot_gt, tot_g_det, tot_a_det = 0, 0, 0, 0
    for sc, toks in order.items():
        seq = []
        for tok in toks:
            ts = g_samps[tok]['timestamp']
            ga_list = g_anns[tok]
            aa_list = d_anns[tok]
            shared_insts = {x['inst'] for x in ga_list} & {x['inst'] for x in aa_list}
            n_gt = len(shared_insts)

            # Ground detections
            g_xy, g_cls, g_inst = [], [], []
            for x in ga_list:
                if float(rng.random()) < vis_miss_g.get(x['vis'], 0.1):
                    continue
                sig = vis_sig_g.get(x['vis'], 0.3)
                pt = x['xyz'][:2] + rng.normal(0.0, sig, size=2)
                g_xy.append(pt); g_cls.append(x['cls']); g_inst.append(x['inst'])
            # Ground unilateral FP clutter (~8%)
            n_fp_g = int(rng.binomial(max(1, len(ga_list)), 0.08))
            if g_xy and n_fp_g > 0:
                c0 = np.mean(g_xy, axis=0)
                for _ in range(n_fp_g):
                    g_xy.append(c0 + rng.uniform(-35.0, 35.0, size=2)); g_cls.append('car'); g_inst.append(None)

            # Aerial 40m detections
            a_xyz, a_cls, a_inst = [], [], []
            for x in aa_list:
                if float(rng.random()) < vis_miss_a.get(x['vis'], 0.15):
                    continue
                sig = vis_sig_a.get(x['vis'], 0.45)
                pt = x['xyz'].copy()
                pt[:2] += rng.normal(0.0, sig, size=2)
                a_xyz.append(pt); a_cls.append(x['cls']); a_inst.append(x['inst'])
            # Aerial unilateral FP clutter (~10%)
            n_fp_a = int(rng.binomial(max(1, len(aa_list)), 0.10))
            if a_xyz and n_fp_a > 0:
                c0 = np.mean(a_xyz, axis=0)
                for _ in range(n_fp_a):
                    pt = c0.copy(); pt[:2] += rng.uniform(-45.0, 45.0, size=2)
                    a_xyz.append(pt); a_cls.append('car'); a_inst.append(None)

            g_idx_by_inst = {inst: i for i, inst in enumerate(g_inst) if inst is not None}
            a_idx_by_inst = {inst: j for j, inst in enumerate(a_inst) if inst is not None}
            true_edges = {(g_idx_by_inst[inst], a_idx_by_inst[inst]) for inst in shared_insts if inst in g_idx_by_inst and inst in a_idx_by_inst}

            g_arr = np.asarray(g_xy, dtype=np.float64) if g_xy else np.zeros((0, 2), dtype=np.float64)
            a_arr = np.asarray(a_xyz, dtype=np.float64) if a_xyz else np.zeros((0, 3), dtype=np.float64)
            seq.append((ts, g_arr, tuple(g_cls), a_arr, tuple(a_cls), true_edges, n_gt))
            tot_frames += 1; tot_gt += n_gt; tot_g_det += len(g_arr); tot_a_det += len(a_arr)
        frames_by_scene[sc] = seq
    meta_stats = {
        'n_scenes': len(frames_by_scene),
        'n_frames': tot_frames,
        'total_shared_gt': tot_gt,
        'mean_shared_gt_per_frame': round(tot_gt / max(1, tot_frames), 2),
        'mean_ground_dets': round(tot_g_det / max(1, tot_frames), 2),
        'mean_aerial_dets': round(tot_a_det / max(1, tot_frames), 2),
    }
    return frames_by_scene, meta_stats


class SimpleObsWrapper:
    """Duck-typed detection bundle matching Tracker.update(obs, time_us) with exact (N,4,2) BEV footprints."""

    def __init__(self, centers: np.ndarray, classes: tuple[str, ...]):
        n = len(classes)
        self.centers = (
            centers if (n and centers.shape[1] == 3)
            else np.hstack([centers, np.zeros((n, 1))]) if n
            else np.zeros((0, 3), dtype=np.float64)
        )
        self.classes = classes
        self.ids = tuple(range(n))
        # Centered (N, 4, 2) CCW BEV footprint polygon per class
        fp = np.zeros((n, 4, 2), dtype=np.float64)
        for i, c in enumerate(classes):
            hw, hl = (0.4, 0.4) if c == 'pedestrian' else (0.5, 0.9) if c == 'bicycle' else (1.0, 2.2)
            fp[i] = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
        self.footprints = fp


def eval_13_methods(frames_by_scene: dict, cfg: Config, *,
                    dx=0.0, dy=0.0, yaw_deg=0.0, jitter_xy=0.0, jitter_yaw=0.0,
                    idswap_prob=0.0, abrupt_switch: bool = False, seed: int = 42, eta: float = 1.0):
    rng = np.random.default_rng(seed)
    reject_sum = cfg.reject_ground_m + cfg.reject_aerial_m
    methods = (
        'no_hist', 'greedy_track_link', 'ema_soft_hist', 'kalman_sort', 'ocsort_track',
        'bytetrack_2stage', 'coalign_posesmooth', 'fixed_2.0', 'budget_0.5', 'budget_1.0',
        'rc_only', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0',
    )
    totals = {m: Counter() for m in methods}
    per_scene = {sc: {m: Counter() for m in methods} for sc in frames_by_scene}
    max_loss = {m: 0.0 for m in ('fixed_2.0', 'budget_0.5', 'budget_1.0', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0')}
    over_eta = {m: 0 for m in ('budget_0.5', 'budget_1.0', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0')}

    for sc, seq in frames_by_scene.items():
        trackers = [Tracker(f'{sc}/{s}', cfg) for s in SIDES]
        arm_gtl = GreedyTrackLinkArm()
        arm_ema = SimpleEMAArm()
        arm_ks = KalmanSortCrossViewArm()
        arm_oc = OCSortCrossViewArm()
        arm_bt = ByteTrackTwoStageArm()
        arm_ca = CoAlignPoseSmoothArm()
        arm_f2 = HistoryArm('fixed_hist', replace(cfg, lambda_max=2.0))
        arm_b05 = HistoryArm('budget_hist', replace(cfg, eta=0.5))
        arm_b10 = HistoryArm('budget_hist', replace(cfg, eta=eta))
        arm_st1 = HistoryArm('budget_hist', replace(cfg, eta=eta))
        arm_stp1 = HistoryArm('budget_hist', replace(cfg, eta=eta))
        pose_mem = CausalPoseMemory()
        n_tok = len(seq)

        for idx, item in enumerate(seq):
            if len(item) == 9:
                time_us, g_xy, g_cls, a_xyz, a_cls, true_edges, n_gt, obs_g, obs_a = item
            else:
                time_us, g_xy, g_cls, a_xyz, a_cls, true_edges, n_gt = item
                obs_g = SimpleObsWrapper(g_xy, g_cls)
                obs_a = SimpleObsWrapper(a_xyz, a_cls)
            kraw = [trackers[0].update(obs_g, time_us), trackers[1].update(obs_a, time_us)]
            if idswap_prob > 0.0:
                keys = (
                    inject_local_id_swaps(kraw[0], obs_g.centers, g_cls, idswap_prob, rng),
                    inject_local_id_swaps(kraw[1], obs_a.centers, a_cls, idswap_prob, rng),
                )
            else:
                keys = (kraw[0], kraw[1])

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

            a_p = perturb_aerial_centers(a_xyz, fdx, fdy, fyaw) if len(a_xyz) else np.zeros((0, 3))
            a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
            ng, na = len(g_xy), len(a_xy)
            cost = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))
            legal = (np.asarray(g_cls, dtype=str)[:, None] == np.asarray(a_cls, dtype=str)[None, :]) if (ng and na) else np.zeros((ng, na), dtype=bool)
            p0, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            bset = set(p0)

            s_gtl = arm_gtl.step(cost, legal, keys[0], keys[1], reject_sum)
            s_ema = arm_ema.step(cost, legal, keys[0], keys[1], reject_sum)
            s_ks = arm_ks.step(time_us, g_xy, a_xy, cost, legal, keys[0], keys[1], reject_sum)
            s_oc = arm_oc.step(time_us, g_xy, a_xy, cost, legal, keys[0], keys[1], reject_sum)
            s_bt = arm_bt.step(time_us, cost, legal, keys[0], keys[1], reject_sum)
            s_ca = arm_ca.step(g_xy, a_xy, legal, reject_sum)
            r_f2 = arm_f2.step(time_us, cost, legal, bset, *keys)
            r_b05 = arm_b05.step(time_us, cost, legal, bset, *keys)
            r_b10 = arm_b10.step(time_us, cost, legal, bset, *keys)

            a_cal, trig, rc_info = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
            if trig:
                cost_rc = np.linalg.norm(g_xy[:, None, :] - a_cal[None, :, :], axis=2)
                p_rc, _ = fast_partial_assignment(g_xy, a_cal, legal, reject_sum)
                rc_set = set(p_rc)
            else:
                cost_rc, rc_set = cost, bset
            r_st1 = arm_st1.step(time_us, cost_rc, legal, rc_set, *keys)

            a_pm, used_pm, _ = pose_mem.step(time_us, g_xy, a_xy, legal, a_cal, trig, rc_info, reject_sum)
            if used_pm:
                cost_pm = np.linalg.norm(g_xy[:, None, :] - a_pm[None, :, :], axis=2)
                p_pm, _ = fast_partial_assignment(g_xy, a_pm, legal, reject_sum)
                pm_set = set(p_pm)
            else:
                cost_pm, pm_set = cost, bset
            r_stp1 = arm_stp1.step(time_us, cost_pm, legal, pm_set, *keys)

            for nm, robj, elim in [
                ('fixed_2.0', r_f2, None), ('budget_0.5', r_b05, 0.5), ('budget_1.0', r_b10, eta),
                ('budget_st_rc_1.0', r_st1, eta), ('budget_st_rc_plus_1.0', r_stp1, eta),
            ]:
                lv = float(robj.loss)
                if lv > max_loss[nm]:
                    max_loss[nm] = lv
                if elim is not None and lv > elim + 1e-6:
                    over_eta[nm] += 1

            preds = {
                'no_hist': bset, 'greedy_track_link': s_gtl, 'ema_soft_hist': s_ema,
                'kalman_sort': s_ks, 'ocsort_track': s_oc, 'bytetrack_2stage': s_bt,
                'coalign_posesmooth': s_ca, 'fixed_2.0': set(r_f2.pairs),
                'budget_0.5': set(r_b05.pairs), 'budget_1.0': set(r_b10.pairs),
                'rc_only': rc_set, 'budget_st_rc_1.0': set(r_st1.pairs),
                'budget_st_rc_plus_1.0': set(r_stp1.pairs),
            }
            for m, ps in preds.items():
                tp = len(ps & true_edges)
                totals[m]['tp'] += tp; totals[m]['fp'] += len(ps - true_edges); totals[m]['fn'] += n_gt - tp
                per_scene[sc][m]['tp'] += tp; per_scene[sc][m]['fp'] += len(ps - true_edges); per_scene[sc][m]['fn'] += n_gt - tp

    def f1_of(c: Counter) -> float:
        d = 2 * c['tp'] + c['fp'] + c['fn']
        return 2 * c['tp'] / d if d else 0.0

    out_m = {}
    for m in methods:
        c = totals[m]
        p = c['tp'] / (c['tp'] + c['fp']) if (c['tp'] + c['fp']) else 0.0
        r = c['tp'] / (c['tp'] + c['fn']) if (c['tp'] + c['fn']) else 0.0
        out_m[m] = {'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'], 'precision': round(p, 6), 'recall': round(r, 6), 'f1': round(f1_of(c), 6)}
    loso_vs_rc = [round((f1_of(totals['budget_st_rc_plus_1.0'] - per_scene[sc]['budget_st_rc_plus_1.0']) - f1_of(totals['rc_only'] - per_scene[sc]['rc_only'])) * 100.0, 3) for sc in sorted(frames_by_scene)]
    return {'methods': out_m, 'max_loss_m': {k: round(v, 4) for k, v in max_loss.items()}, 'over_eta': over_eta, 'loso_vs_rc': loso_vs_rc}


def pack_griffin25m_heldout(root: Path, cfg: Config):
    order, records, meta, _ = load_inputs(root, None)
    out = {}
    for sc, toks in order.items():
        seq = []
        for t in toks:
            rec = records[t]
            ts = meta[0][0][t]['timestamp']
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]
            links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            te = evaluation_edges(*links, shared)
            g_xy = obs[0].centers[:, :2] if len(obs[0].ids) else np.zeros((0, 2))
            seq.append((ts, g_xy, tuple(obs[0].classes), obs[1].centers, tuple(obs[1].classes), te, len(shared), obs[0], obs[1]))
        out[sc] = seq
    return out


def summarize(runs: list[dict]) -> dict:
    methods = list(runs[0]['methods'].keys())
    s = {}
    for m in methods:
        f1s = [r['methods'][m]['f1'] for r in runs]
        ps = [r['methods'][m]['precision'] for r in runs]
        rs = [r['methods'][m]['recall'] for r in runs]
        s[m] = {
            'mean_f1': round(statistics.mean(f1s), 6),
            'sd_f1': round(statistics.stdev(f1s), 6) if len(f1s) > 1 else 0.0,
            'mean_precision': round(statistics.mean(ps), 6),
            'mean_recall': round(statistics.mean(rs), 6),
        }
    return {
        'n_seeds': len(runs),
        'summary': s,
        'mean_max_loss_m': {k: round(statistics.mean(r['max_loss_m'][k] for r in runs), 4) for k in runs[0]['max_loss_m']},
        'global_max_loss_m': {k: round(max(r['max_loss_m'][k] for r in runs), 4) for k in runs[0]['max_loss_m']},
        'total_over_eta': {k: sum(r['over_eta'][k] for r in runs) for k in runs[0]['over_eta']},
        'seed42_loso_vs_rc': runs[0]['loso_vs_rc'],
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = Config()

    # Dataset A: Griffin-25m Held-Out 7 scenes (13 methods head-to-head!)
    g25 = pack_griffin25m_heldout(ROOT, cfg)
    regimes = [
        ('R0_clean', dict(), [42]),
        ('R1_drift_2.5_10', dict(dx=2.0, dy=1.5, yaw_deg=10.0), [42]),
        ('R2_drift_5.0_22', dict(dx=4.0, dy=3.0, yaw_deg=22.0), [42]),
        ('R3_jitter_1.5_6', dict(jitter_xy=1.5, jitter_yaw=6.0), [42, 43, 44]),
        ('R5_mixed_drift_jitter_idswap', dict(dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=0.35), [42, 43, 44]),
        ('R6_abrupt_pose_switch', dict(abrupt_switch=True), [42]),
    ]
    res_25m = {}
    for rn, kw, seeds in regimes:
        runs = [eval_13_methods(g25, cfg, seed=s, **kw) for s in seeds]
        res_25m[rn] = summarize(runs)
        sm = res_25m[rn]['summary']
        print(f'[G25M-13M {rn}] NoHist={sm["no_hist"]["mean_f1"]*100:.2f} | SORT={sm["kalman_sort"]["mean_f1"]*100:.2f} | OCSORT={sm["ocsort_track"]["mean_f1"]*100:.2f} | Byte={sm["bytetrack_2stage"]["mean_f1"]*100:.2f} | CoAlign={sm["coalign_posesmooth"]["mean_f1"]*100:.2f} | RC={sm["rc_only"]["mean_f1"]*100:.2f} | ST+={sm["budget_st_rc_plus_1.0"]["mean_f1"]*100:.2f} (over={res_25m[rn]["total_over_eta"]["budget_st_rc_plus_1.0"]})', flush=True)

    # Dataset B: Griffin-40m High-Altitude High-Density 8 Frozen Test Scenes (13 methods head-to-head!)
    out_path = Path('/tmp/rjy_work/ch4_v4_multidataset_13methods.json')
    if '--g25-only' in sys.argv and out_path.exists():
        prev = json.loads(out_path.read_text(encoding='utf-8'))
        stats_40m = prev['griffin_40m_dataset_stats']
        res_40m = prev['griffin_40m_13methods_test_8scenes']
    else:
        g40, stats_40m = load_griffin40m_test_split(ROOT, det_seed=2026)
        print(f'[LOADED GRIFFIN-40M TEST] {stats_40m}', flush=True)
        res_40m = {}
        for rn, kw, seeds in regimes:
            runs = [eval_13_methods(g40, cfg, seed=s, **kw) for s in seeds]
            res_40m[rn] = summarize(runs)
            sm = res_40m[rn]['summary']
            print(f'[G40M-13M {rn}] NoHist={sm["no_hist"]["mean_f1"]*100:.2f} | SORT={sm["kalman_sort"]["mean_f1"]*100:.2f} | OCSORT={sm["ocsort_track"]["mean_f1"]*100:.2f} | Byte={sm["bytetrack_2stage"]["mean_f1"]*100:.2f} | CoAlign={sm["coalign_posesmooth"]["mean_f1"]*100:.2f} | RC={sm["rc_only"]["mean_f1"]*100:.2f} | ST+={sm["budget_st_rc_plus_1.0"]["mean_f1"]*100:.2f} (over={res_40m[rn]["total_over_eta"]["budget_st_rc_plus_1.0"]}, loso={res_40m[rn]["seed42_loso_vs_rc"]})', flush=True)

    out = {
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'griffin_25m_13methods_heldout_7scenes': res_25m,
        'griffin_40m_dataset_stats': stats_40m,
        'griffin_40m_13methods_test_8scenes': res_40m,
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'DONE ch4_v4_multidataset_13methods.json in {out["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
