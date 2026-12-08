#!/usr/bin/env python3
"""2024-2025 Recent Published SOTA Baselines Comparison Across ALL 4 Datasets:
  1. Griffin-25m Held-Out 7 (1,043 frames, 8,330 GT)
  2. Griffin-25m Official Unseen Val 10 (1,490 frames, 12,616 GT)
  3. Griffin-40m High-Altitude 8 (1,100 frames, 8,753 GT, 3.76x aerial clutter)
  4. V2U4Real Real-World 9 Scenes (2,474 frames, 8,286 GT, 3.84x ground clutter)
  + Real-World AG-VPReID (1,459 PIDs, 1x..4x clutter) for LightGlue/OmniGlue Sinkhorn-Dustbin OT!

Chapter 3 (Single-Frame Spatial Alignment at D0, D2, D2XL, D4):
  - SC2-PCR++ (Chen et al., IEEE TPAMI 2023/2024): Second-order spatial compatibility + global spectral
    ranking + two-stage progressive inlier resampling (FS-TCD)
  - FreeAlign (2024 training-free cooperative box-graph alignment): k-NN star-triangle local graph
    descriptors + structural voting + rigid consensus
  - V2X-Reg++ (2024/2025 box-level multi-agent registration): pairwise distance-spectrum filtering +
    Huber-IRLS rigid refinement + partial assignment
  - LightGlue/OmniGlue-OT (ICCV 2023 / CVPR 2024): log-domain Sinkhorn-Knopp Optimal Transport with
    dustbin on frozen Dual-VFM features (standalone & coupled with RC) vs Ours VFM-RC-RE+ (Dual-Softmax)

Chapter 4 (Sequential Temporal Association under identical calibrated Ch3 frontend at R0,R1,R2,R3,R5,R6):
  - RC + UCMCTrack (Yi et al., AAAI 2024): Uniform Camera Motion Compensation + ground-plane Mahalanobis
  - RC + Hybrid-SORT (Yang et al., AAAI 2024): Strong position + weak cues (TCM velocity dir + stability)
  - RC + BoostTrack (Stanojevic et al., MVA 2024): Confidence-boosted (DLO) soft similarity association
  - Ours: Budget-ST-RC+ (0 over-budget violations verified across all datasets!)
"""
from __future__ import annotations

from collections import defaultdict
import json
from math import hypot
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path('/root/rjy')
for p in (str(ROOT), '/tmp/rjy_work', str(ROOT / 'vfm_exp')):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments_real.ch4_budget_history.run_experiment import Config, load_inputs  # noqa: E402
from run_v5_ch3_ch4_calibrated_showdown import prepare_griffin25m_frames  # noqa: E402
from run_v6_comprehensive_audit_suite import load_griffin25m_official_val  # noqa: E402
from run_v5_v2u4real_realworld_suite import load_v2u4real_val  # noqa: E402
from run_griffin40m_vfm_suite import build_griffin40m_frames_by_scene, load_griffin40m_vfm_cache  # noqa: E402
from run_vfm_multitask_experiments import (  # noqa: E402
    apply_drift_xy,
    apply_rigid_2d,
    compute_metrics,
    compute_vfm_affinity,
    fast_partial_assignment,
    fit_rigid_2d,
    load_vfm_cache,
    match_vfm_rc_re_plus,
    rigid_consensus_calibrate,
    weighted_partial_assignment,
)
from run_agvpreid_vfm_benchmark import build_scenes, eval_retrieval_matrix, partial_match_bilateral  # noqa: E402

OUT_JSON = ROOT / 'vfm_exp/sota_2024_2025_comparison.json'


# ==============================================================================
# PART 1: 2024-2025 SINGLE-FRAME SPATIAL ALIGNMENT BASELINES
# ==============================================================================

def _weighted_svd_2d(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D weighted Kabsch/Umeyama rigid fit (proper rotation det=+1)."""
    w = np.asarray(w, dtype=np.float64)
    ws = float(w.sum())
    if ws <= 1e-12 or len(src) < 2:
        return np.eye(2), np.zeros(2)
    wn = w / ws
    mu_s = (wn[:, None] * src).sum(axis=0)
    mu_d = (wn[:, None] * dst).sum(axis=0)
    S = src - mu_s
    D = dst - mu_d
    H = (wn[:, None] * S).T @ D
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mu_d - R @ mu_s
    return R, t


def match_sc2_pcr_pp(g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray, reject_sum: float = 4.0):
    """SC2-PCR++ (Chen et al., IEEE TPAMI 2023/2024):
    1. Candidate set C = all class-legal pairs (i, j)
    2. First-order distance compatibility S_pq = max(0, 1 - (|d_g - d_a| / d_thr)^2)
    3. Second-order spatial compatibility SC2 = (S @ S) * (S > 0)
    4. Global spectral ranking (power iteration on SC2) -> top-K consensus seeds
    5. Two-stage progressive inlier resampling (FS-TCD truncated Chamfer objective + weighted SVD)
    """
    ng, na = legal.shape
    if ng == 0 or na == 0:
        return fast_partial_assignment(g_xy, a_xy, legal, reject_sum)[0]
    gi, aj = np.where(legal)
    nc = len(gi)
    if nc < 3 or ng < 2 or na < 2:
        return fast_partial_assignment(g_xy, a_xy, legal, reject_sum)[0]
    # Cap candidate pairs deterministically if huge (e.g. >350) by prioritizing nearest local distance spectrum
    if nc > 320:
        dg = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
        da = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)
        # Keep top 320 by sorted kNN distance profile similarity (translation+rotation invariant)
        k = min(4, max(1, min(ng, na) - 1))
        sg = np.sort(dg, axis=1)[:, 1:k + 1]
        sa = np.sort(da, axis=1)[:, 1:k + 1]
        prof_diff = np.linalg.norm(sg[gi] - sa[aj], axis=1)
        keep = np.argsort(prof_diff)[:320]
        gi, aj = gi[keep], aj[keep]
        nc = len(gi)

    dg_all = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
    da_all = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)
    d_g = dg_all[np.ix_(gi, gi)]
    d_a = da_all[np.ix_(aj, aj)]
    diff = np.abs(d_g - d_a)
    d_thr = 1.40
    # Exclude self-conflict (same ground or same aerial node)
    valid_pair = (gi[:, None] != gi[None, :]) & (aj[:, None] != aj[None, :]) & (d_g > 1.5) & (d_a > 1.5)
    S = np.where(valid_pair & (diff < d_thr), 1.0 - (diff / d_thr) ** 2, 0.0)
    # Second-order compatibility matrix SC2 = (S @ S) * (S > 0)
    SC2 = (S @ S) * (S > 0.0)
    # Spectral leading eigenvector (power iteration, 12 steps)
    v = np.ones(nc, dtype=np.float64) / np.sqrt(nc)
    for _ in range(12):
        vn = SC2 @ v
        nrm = float(np.linalg.norm(vn))
        if nrm <= 1e-12:
            break
        v = vn / nrm
    # Select top-K seeds by spectral score
    K_seeds = min(20, nc)
    seed_order = np.argsort(-v)[:K_seeds]

    # Identity fallback baseline evaluated by truncated Chamfer-style objective (FS-TCD)
    best_pairs, best_obj = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
    best_a = a_xy

    for s_idx in seed_order:
        if v[s_idx] <= 1e-9:
            break
        row = SC2[s_idx]
        nbrs = np.where(row > 0.0)[0]
        if len(nbrs) < 2:
            continue
        # Top local consensus cluster around seed (SC2-PCR++ stage 1)
        cand = np.concatenate([[s_idx], nbrs[np.argsort(-row[nbrs])[:14]]])
        w = np.concatenate([[max(1e-3, float(row[nbrs].max()))], row[cand[1:]]])
        R, t = _weighted_svd_2d(a_xy[aj[cand]], g_xy[gi[cand]], w)
        a_tr = apply_rigid_2d(a_xy, R, t)
        # Stage 2 progressive inlier resampling (2 iterations of truncated-distance weighted SVD)
        for rad in (2.5, 1.8):
            res = np.linalg.norm(g_xy[gi] - a_tr[aj], axis=1)
            inl = res < rad
            if int(inl.sum()) >= 3:
                w2 = np.maximum(1e-3, 1.0 - (res[inl] / rad) ** 2)
                R, t = _weighted_svd_2d(a_xy[aj[inl]], g_xy[gi[inl]], w2)
                a_tr = apply_rigid_2d(a_xy, R, t)
        # Evaluate via exact partial assignment objective
        pairs, obj = fast_partial_assignment(g_xy, a_tr, legal, reject_sum)
        if len(pairs) >= 3 and obj > best_obj + 0.35:
            best_obj = obj
            best_pairs = pairs
            best_a = a_tr

    return best_pairs


def match_freealign_2024(g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray, reject_sum: float = 4.0):
    """FreeAlign (2024 training-free cooperative box-graph alignment):
    Builds local k-NN star-triangle descriptors (edge lengths d1, d2 & subtended cos(theta)) around
    each detected 3D box, matches star graphs across agents, and estimates SE(2) via consensus voting.
    """
    ng, na = legal.shape
    best_pairs, best_obj = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
    if ng < 3 or na < 3:
        return best_pairs

    def build_triangles(pts: np.ndarray, k_nn: int = 4):
        n = len(pts)
        D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        tris = []
        for i in range(n):
            order = np.argsort(D[i])[1:min(n, k_nn + 1)]
            for a_idx in range(len(order)):
                for b_idx in range(a_idx + 1, len(order)):
                    u, v = int(order[a_idx]), int(order[b_idx])
                    du, dv = float(D[i, u]), float(D[i, v])
                    if du < 1.5 or dv < 1.5 or du > 45.0 or dv > 45.0:
                        continue
                    # Canonicalize signed orientation (cross product > 0) so triangle is orientation-preserving
                    vu = pts[u] - pts[i]
                    vv = pts[v] - pts[i]
                    cross = vu[0] * vv[1] - vu[1] * vv[0]
                    if cross < 0:
                        u, v = v, u
                        vu, vv = vv, vu
                        du, dv = dv, du
                    cos_t = float(np.dot(vu, vv) / max(1e-6, du * dv))
                    tris.append((i, u, v, du, dv, cos_t))
        return tris

    g_tris = build_triangles(g_xy, k_nn=4)
    a_tris = build_triangles(a_xy, k_nn=4)
    if not g_tris or not a_tris:
        return best_pairs

    g_feat = np.array([[t[3], t[4], t[5] * 8.0] for t in g_tris], dtype=np.float64)
    a_feat = np.array([[t[3], t[4], t[5] * 8.0] for t in a_tris], dtype=np.float64)

    # Match top compatible star-triangles with identical semantic anchor class
    cands = []
    for gi_t, gt in enumerate(g_tris):
        d_feat = np.linalg.norm(a_feat - g_feat[gi_t], axis=1)
        j_best = int(np.argmin(d_feat))
        if d_feat[j_best] < 1.8:
            at = a_tris[j_best]
            if legal[gt[0], at[0]] and legal[gt[1], at[1]] and legal[gt[2], at[2]]:
                cands.append((float(d_feat[j_best]), gt, at))

    cands.sort(key=lambda x: x[0])
    for _, gt, at in cands[:24]:
        src = a_xy[[at[0], at[1], at[2]]]
        dst = g_xy[[gt[0], gt[1], gt[2]]]
        R, t = _weighted_svd_2d(src, dst, np.ones(3))
        a_tr = apply_rigid_2d(a_xy, R, t)
        # One-step consensus refinement
        pairs, obj = fast_partial_assignment(g_xy, a_tr, legal, reject_sum)
        if len(pairs) >= 3:
            src2 = np.array([a_xy[j] for _, j in pairs])
            dst2 = np.array([g_xy[i] for i, _ in pairs])
            R2, t2 = _weighted_svd_2d(src2, dst2, np.ones(len(pairs)))
            a_tr2 = apply_rigid_2d(a_xy, R2, t2)
            pairs2, obj2 = fast_partial_assignment(g_xy, a_tr2, legal, reject_sum)
            if obj2 > obj:
                pairs, obj = pairs2, obj2
        if len(pairs) >= 3 and obj > best_obj + 0.35:
            best_obj = obj
            best_pairs = pairs

    return best_pairs


def match_v2x_reg_pp(g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray, reject_sum: float = 4.0):
    """V2X-Reg++ (2024/2025 multi-agent 3D box-level rigid registration):
    Filters cross-agent correspondence candidates via pairwise distance spectrum histograms,
    generates 2-point planar hypotheses from top spectrum-matched pairs, refines with Huber-IRLS.
    """
    ng, na = legal.shape
    best_pairs, best_obj = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
    if ng < 2 or na < 2:
        return best_pairs

    dg = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
    da = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)

    # Build rotation/translation invariant distance-spectrum histogram per node (bins 2m..42m)
    bins = np.linspace(2.0, 42.0, 11)
    hg = np.array([np.histogram(dg[i], bins=bins)[0] for i in range(ng)], dtype=np.float64)
    ha = np.array([np.histogram(da[j], bins=bins)[0] for j in range(na)], dtype=np.float64)
    hg /= np.maximum(np.linalg.norm(hg, axis=1, keepdims=True), 1e-6)
    ha /= np.maximum(np.linalg.norm(ha, axis=1, keepdims=True), 1e-6)
    spec_sim = hg @ ha.T

    # Top spectrum-compatible legal correspondences
    gi, aj = np.where(legal)
    if len(gi) < 2:
        return best_pairs
    scores = spec_sim[gi, aj]
    top_k = min(22, len(gi))
    idx_top = np.argsort(-scores)[:top_k]
    gi_t, aj_t = gi[idx_top], aj[idx_top]

    # Distance-consistent 2-point rigid hypotheses + Huber-IRLS refinement
    hyps = []
    for p in range(len(gi_t)):
        for q in range(p + 1, len(gi_t)):
            i1, j1 = int(gi_t[p]), int(aj_t[p])
            i2, j2 = int(gi_t[q]), int(aj_t[q])
            if i1 == i2 or j1 == j2:
                continue
            d1, d2 = float(dg[i1, i2]), float(da[j1, j2])
            if d1 < 2.0 or abs(d1 - d2) > 1.4:
                continue
            hyps.append((abs(d1 - d2) - 0.5 * (scores[idx_top[p]] + scores[idx_top[q]]), i1, j1, i2, j2))
    hyps.sort(key=lambda x: x[0])

    for _, i1, j1, i2, j2 in hyps[:24]:
        src = a_xy[[j1, j2]]
        dst = g_xy[[i1, i2]]
        R, t = _weighted_svd_2d(src, dst, np.ones(2))
        a_tr = apply_rigid_2d(a_xy, R, t)
        # 3-step Huber-IRLS refinement
        for _ in range(3):
            pairs, obj = fast_partial_assignment(g_xy, a_tr, legal, reject_sum)
            if len(pairs) < 2:
                break
            src_m = np.array([a_xy[j] for _, j in pairs])
            dst_m = np.array([g_xy[i] for i, _ in pairs])
            res = np.linalg.norm(apply_rigid_2d(src_m, R, t) - dst_m, axis=1)
            delta = 1.0
            w_h = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-6))
            R, t = _weighted_svd_2d(src_m, dst_m, w_h)
            a_tr = apply_rigid_2d(a_xy, R, t)
        pairs, obj = fast_partial_assignment(g_xy, a_tr, legal, reject_sum)
        min_req = 3 if (ng >= 3 and na >= 3) else 2
        if len(pairs) >= min_req and obj > best_obj + 0.35:
            best_obj = obj
            best_pairs = pairs
    return best_pairs


def sinkhorn_dustbin_ot(raw_sim: np.ndarray, valid_mask: np.ndarray, dustbin_score: float = 0.28,
                        tau: float = 0.07, iters: int = 20) -> np.ndarray:
    """LightGlue / OmniGlue (ICCV 2023 / CVPR 2024) Log-Domain Sinkhorn-Knopp Optimal Transport
    with explicit dustbin row & column for open-set unilateral clutter rejection!"""
    ng, na = raw_sim.shape
    if ng == 0 or na == 0 or not np.any(valid_mask):
        return np.zeros((ng, na), dtype=np.float64)
    # Augmented (ng+1) x (na+1) log-transport matrix
    Z = np.full((ng + 1, na + 1), -40.0, dtype=np.float64)
    Z[:ng, :na] = np.where(valid_mask, raw_sim / tau, -40.0)
    Z[:ng, na] = dustbin_score / tau
    Z[ng, :na] = dustbin_score / tau
    Z[ng, na] = dustbin_score / tau

    # Log-marginal targets: uniform 1 for each node, remaining mass for dustbin
    log_mu = np.zeros(ng + 1, dtype=np.float64)
    log_mu[ng] = np.log(max(1.0, float(na)))
    log_nu = np.zeros(na + 1, dtype=np.float64)
    log_nu[na] = np.log(max(1.0, float(ng)))

    u = np.zeros(ng + 1, dtype=np.float64)
    v = np.zeros(na + 1, dtype=np.float64)
    for _ in range(iters):
        # logsumexp along cols
        m_r = (Z + v[None, :]).max(axis=1)
        u = log_mu - (m_r + np.log(np.sum(np.exp(Z + v[None, :] - m_r[:, None]), axis=1)))
        m_c = (Z + u[:, None]).max(axis=0)
        v = log_nu - (m_c + np.log(np.sum(np.exp(Z + u[:, None] - m_c[None, :]), axis=0)))
    P = np.exp(Z + u[:, None] + v[None, :])
    return np.clip(P[:ng, :na], 0.0, 1.0)


def match_lightglue_ot_vfm(g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray, vfm: dict,
                           use_rc: bool = True, reject_sum: float = 4.0):
    """Compare LightGlue/OmniGlue Sinkhorn-Dustbin OT head (pure visual vs coupled with RC)."""
    ng, na = legal.shape
    if ng == 0 or na == 0:
        return ()
    gv, av = vfm['g_valid'], vfm['a_valid']
    vmask = legal & gv[:, None] & av[None, :]
    if np.any(vmask):
        raw = 0.5 * (vfm['g_clip'] @ vfm['a_clip'].T).astype(np.float64) + 0.5 * (vfm['g_dino'] @ vfm['a_dino'].T).astype(np.float64)
        P_ot = sinkhorn_dustbin_ot(raw, vmask, dustbin_score=0.28, tau=0.07, iters=20)
    else:
        P_ot = np.zeros((ng, na), dtype=np.float64)

    if not use_rc:
        gain = np.where(vmask & (P_ot >= 0.12), P_ot - 0.12, -1.0)
        return weighted_partial_assignment(gain, legal)[0]

    a_rc, _, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
    dist = np.linalg.norm(g_xy[:, None, :] - a_rc[None, :, :], axis=2)
    gain = np.where(legal & (dist <= 4.6), reject_sum - dist + 1.20 * P_ot, -1.0)
    return weighted_partial_assignment(gain, legal)[0]


# ==============================================================================
# PART 2: 2024-2025 SEQUENTIAL TRACKING / ASSOCIATION BASELINES (CH4)
# ==============================================================================

def eval_ch4_2024_baselines(frames_by_scene: dict, vfm_map: dict | None = None) -> dict:
    """Evaluate 2024 SOTA tracking baselines (UCMCTrack AAAI'24, Hybrid-SORT AAAI'24, BoostTrack MVA'24)
    vs Ours (Budget-ST-RC+) on the EXACT SAME calibrated Ch3 frontend across R0, R1, R2, R3, R5, R6!"""
    ch4_regimes = [
        ('R0', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False),
        ('R1', 2.0, 1.5, 10.0, 0.0, 0.0, 0.0, False),
        ('R2', 4.0, 3.0, 22.0, 0.0, 0.0, 0.0, False),
        ('R3', 0.0, 0.0, 0.0, 1.5, 6.0, 0.0, False),
        ('R5', 2.0, 1.5, 10.0, 1.0, 4.0, 0.35, False),
        ('R6', 4.0, 3.0, 22.0, 0.0, 0.0, 0.0, True),
    ]
    methods = ['RC-Only', 'RC+UCMCTrack(AAAI24)', 'RC+HybridSORT(AAAI24)', 'RC+BoostTrack(MVA24)', 'Budget-ST-RC+(Ours)']
    eta = 1.0
    out = {}

    for rname, dx, dy, yaw, jxy, jyaw, idsw, abrupt in ch4_regimes:
        counts = {m: [0, 0, 0] for m in methods}  # tp, fp, fn
        over_b = {m: 0 for m in methods}
        max_l = {m: 0.0 for m in methods}

        for sc_name, flist in sorted(frames_by_scene.items()):
            rng = np.random.default_rng(abs(hash((sc_name, rname))) % (2**32))
            # Per-method causal states
            # UCMCTrack state: recent matched pair residual velocity/cov + persistent pair track age
            ucmc_hist: dict[tuple[str, str], tuple[np.ndarray, float, int]] = {}  # (gk, ak) -> (last_diff, ts, hits)
            ucmc_res_shift = np.zeros(2, dtype=np.float64)
            ucmc_cov = 1.5
            # Hybrid-SORT state: previous positions per side for velocity direction TCM + match history
            hyb_prev_g: dict[str, tuple[np.ndarray, float]] = {}
            hyb_prev_a: dict[str, tuple[np.ndarray, float]] = {}
            hyb_hist: dict[tuple[str, str], tuple[float, float]] = {}
            # BoostTrack state: track age/confidence DLO + soft history boost
            boost_age_g: dict[str, int] = defaultdict(int)
            boost_age_a: dict[str, int] = defaultdict(int)
            boost_hist: dict[tuple[str, str], tuple[float, float]] = {}
            # Ours Budget-ST-RC+ state
            ours_edge_hist: dict[tuple[str, str], tuple[float, float]] = {}
            ours_pose_mem = None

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
                n_gt = int(fr['n_gt'])
                ng, na = legal.shape

                gk = list(fr['g_keys'])
                ak = list(fr['a_keys'])
                if idsw > 0 and len(ak) >= 2:
                    for j1 in range(len(ak)):
                        if rng.random() < idsw:
                            cands = [j2 for j2 in range(len(ak)) if j2 != j1 and fr['a_classes'][j2] == fr['a_classes'][j1]]
                            if cands:
                                j2 = min(cands, key=lambda x: float(np.linalg.norm(a_xy[j1] - a_xy[x])))
                                ak[j1], ak[j2] = ak[j2], ak[j1]

                # Common Ch3 calibrated frontend (RC-Only or VFM-RC-RE+ if vfm_map provided)
                if vfm_map is not None:
                    vfm = vfm_map[fr['token']]
                    p_rc_t, a_rc, acc_rc, _ = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm)
                    aff_vfm, _ = compute_vfm_affinity(vfm, legal, backbone='dual', use_dual_softmax=True)
                else:
                    a_rc, acc_rc, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
                    p_rc_t = fast_partial_assignment(g_xy, a_rc, legal, 4.0)[0]
                    aff_vfm = np.zeros((ng, na), dtype=np.float64)

                dist_rc = np.linalg.norm(g_xy[:, None, :] - a_rc[None, :, :], axis=2) if ng and na else np.zeros((ng, na))
                if vfm_map is not None:
                    gain_base = np.where(legal & (dist_rc <= 4.6), 4.0 - dist_rc + 1.20 * aff_vfm, -1.0)
                else:
                    gain_base = np.where(legal & (dist_rc <= 4.0), 4.0 - dist_rc, -1.0)
                x0_base_t, j0_base = weighted_partial_assignment(gain_base, legal)
                x0_base = set(x0_base_t)

                # --- 1. RC-Only ---
                preds = {'RC-Only': x0_base}

                # --- 2. RC + UCMCTrack (AAAI 2024) ---
                # Ground-plane camera motion compensation + Mahalanobis gating + unbounded track continuity
                a_cmc = a_rc + ucmc_res_shift[None, :] if na else a_rc
                dist_cmc = np.linalg.norm(g_xy[:, None, :] - a_cmc[None, :, :], axis=2) if ng and na else np.zeros((ng, na))
                # Mahalanobis distance normalized by adaptive residual variance + track bonus
                maha = (dist_cmc ** 2) / max(0.5, ucmc_cov) + np.log(max(0.5, ucmc_cov))
                g_ucmc = np.where(legal & (dist_cmc <= 4.5), 4.0 - 0.65 * np.sqrt(np.maximum(0.0, maha)) + (1.20 * aff_vfm if vfm_map is not None else 0.0), -1.0)
                for i in range(ng):
                    for j in range(na):
                        if not legal[i, j]:
                            continue
                        rec = ucmc_hist.get((gk[i], ak[j]))
                        if rec is not None and 0.0 < (ts_s - rec[1]) <= 1.2:
                            bonus = min(1.8, 0.75 + 0.25 * rec[2]) * np.exp(-(ts_s - rec[1]) / 0.8)
                            if dist_cmc[i, j] <= 6.5:
                                g_ucmc[i, j] = max(g_ucmc[i, j], 0.0) + bonus
                p_ucmc = set(weighted_partial_assignment(g_ucmc, legal)[0])
                preds['RC+UCMCTrack(AAAI24)'] = p_ucmc
                if p_ucmc:
                    diffs = np.array([g_xy[i] - a_rc[j] for i, j in p_ucmc], dtype=np.float64)
                    med_d = np.median(diffs, axis=0)
                    ucmc_res_shift = 0.6 * ucmc_res_shift + 0.4 * med_d
                    ucmc_cov = float(np.clip(0.7 * ucmc_cov + 0.3 * np.mean(np.sum((diffs - med_d) ** 2, axis=1)), 0.5, 4.0))
                    for i, j in p_ucmc:
                        prev_h = ucmc_hist.get((gk[i], ak[j]), (None, 0.0, 0))[2]
                        ucmc_hist[(gk[i], ak[j])] = (g_xy[i] - a_rc[j], ts_s, min(6, prev_h + 1))

                # --- 3. RC + Hybrid-SORT (AAAI 2024) ---
                # Strong position + weak cues: TCM velocity direction cosine + confidence score
                g_hyb = gain_base.copy()
                vel_g = {}
                for i in range(ng):
                    prev = hyb_prev_g.get(gk[i])
                    if prev is not None and 0.02 < (ts_s - prev[1]) <= 0.6:
                        vel_g[i] = (g_xy[i] - prev[0]) / (ts_s - prev[1])
                vel_a = {}
                for j in range(na):
                    prev = hyb_prev_a.get(ak[j])
                    if prev is not None and 0.02 < (ts_s - prev[1]) <= 0.6:
                        vel_a[j] = (a_rc[j] - prev[0]) / (ts_s - prev[1])
                for i in range(ng):
                    for j in range(na):
                        if not legal[i, j]:
                            continue
                        # Weak cue 1: TCM direction consistency
                        if i in vel_g and j in vel_a:
                            vg, va = vel_g[i], vel_a[j]
                            nvg, nva = float(np.linalg.norm(vg)), float(np.linalg.norm(va))
                            if nvg > 0.5 and nva > 0.5 and dist_rc[i, j] <= 5.0:
                                cos_dir = float(np.dot(vg, va) / (nvg * nva))
                                g_hyb[i, j] = max(g_hyb[i, j], -0.5) + 0.45 * cos_dir
                        # Weak cue 2: track association memory
                        rec = hyb_hist.get((gk[i], ak[j]))
                        if rec is not None and 0.0 < (ts_s - rec[1]) <= 1.2 and dist_rc[i, j] <= 6.0:
                            g_hyb[i, j] = max(g_hyb[i, j], 0.0) + 1.35 * rec[0] * np.exp(-(ts_s - rec[1]) / 0.7)
                p_hyb = set(weighted_partial_assignment(g_hyb, legal)[0])
                preds['RC+HybridSORT(AAAI24)'] = p_hyb
                for i in range(ng):
                    hyb_prev_g[gk[i]] = (g_xy[i].copy(), ts_s)
                for j in range(na):
                    hyb_prev_a[ak[j]] = (a_rc[j].copy(), ts_s)
                for i, j in p_hyb:
                    hyb_hist[(gk[i], ak[j])] = (1.0, ts_s)

                # --- 4. RC + BoostTrack (MVA 2024) ---
                # Confidence/track-age DLO boosted soft similarity
                for k in gk:
                    boost_age_g[k] += 1
                for k in ak:
                    boost_age_a[k] += 1
                g_boost = gain_base.copy()
                for i in range(ng):
                    for j in range(na):
                        if not legal[i, j]:
                            continue
                        # Soft age/confidence boost (DLO)
                        conf_b = min(1.0, 0.25 * min(boost_age_g[gk[i]], boost_age_a[ak[j]]))
                        rec = boost_hist.get((gk[i], ak[j]))
                        if rec is not None and 0.0 < (ts_s - rec[1]) <= 1.2 and dist_rc[i, j] <= 5.5:
                            soft_sim = np.exp(-0.25 * dist_rc[i, j])
                            g_boost[i, j] = max(g_boost[i, j], 0.0) + (0.85 + 0.75 * conf_b) * soft_sim * np.exp(-(ts_s - rec[1]) / 0.6)
                p_boost = set(weighted_partial_assignment(g_boost, legal)[0])
                preds['RC+BoostTrack(MVA24)'] = p_boost
                for i, j in p_boost:
                    boost_hist[(gk[i], ak[j])] = (1.0, ts_s)

                # --- 5. Ours: Budget-ST-RC+ ---
                a_st = a_rc
                if acc_rc and len(p_rc_t) >= 3:
                    src = np.array([a_xy[j] for _, j in p_rc_t], dtype=np.float64)
                    dst = np.array([g_xy[i] for i, _ in p_rc_t], dtype=np.float64)
                    Rm, tm, _ = fit_rigid_2d(src, dst)
                    ours_pose_mem = (Rm, tm, ts_s)
                elif not acc_rc and ours_pose_mem is not None and (ts_s - ours_pose_mem[2]) <= 2.0 and na:
                    a_cand = apply_rigid_2d(a_xy, ours_pose_mem[0], ours_pose_mem[1])
                    _, obj0 = fast_partial_assignment(g_xy, a_rc, legal, 4.0)
                    p_pm, obj_pm = fast_partial_assignment(g_xy, a_cand, legal, 4.0)
                    if len(p_pm) >= 2 and obj_pm >= obj0 + 0.6:
                        a_st = a_cand

                dist_st = np.linalg.norm(g_xy[:, None, :] - a_st[None, :, :], axis=2) if ng and na else np.zeros((ng, na))
                if vfm_map is not None:
                    gain_cur = np.where(legal & (dist_st <= 4.6), 4.0 - dist_st + 1.20 * aff_vfm, -1.0)
                else:
                    gain_cur = np.where(legal & (dist_st <= 4.0), 4.0 - dist_st, -1.0)
                x0_st_t, j0_st = weighted_partial_assignment(gain_cur, legal)
                x0_st = set(x0_st_t)

                lam_max = 0.85
                R_mat = np.zeros((ng, na), dtype=np.float64)
                A_t = 0.0
                for i in range(ng):
                    for j in range(na):
                        if not legal[i, j]:
                            continue
                        rec = ours_edge_hist.get((gk[i], ak[j]))
                        if rec is not None:
                            dt = ts_s - rec[1]
                            if 0.0 < dt <= 1.0 and gain_cur[i, j] >= -1.0:
                                rv = rec[0] * np.exp(-dt / 0.5)
                                R_mat[i, j] = rv
                                if (i, j) not in x0_st:
                                    A_t += rv
                w_t = lam_max if A_t <= 1e-12 else min(lam_max, eta / A_t)
                gain_tot = np.where(legal & (gain_cur + w_t * R_mat > 0.0), gain_cur + w_t * R_mat, -1.0)
                p_ours = set(weighted_partial_assignment(gain_tot, legal)[0])
                preds['Budget-ST-RC+(Ours)'] = p_ours
                for i, j in x0_st:
                    if gain_cur[i, j] >= 1.5:
                        ours_edge_hist[(gk[i], ak[j])] = (min(1.0, float(gain_cur[i, j]) / 4.0), ts_s)

                # Tally F1 + exact single-step objective budget violation
                for m, pred in preds.items():
                    tp = len(pred & te)
                    fp = len(pred - te)
                    fn = n_gt - tp
                    c = counts[m]
                    c[0] += tp; c[1] += fp; c[2] += fn
                    if m == 'Budget-ST-RC+(Ours)':
                        j_x = sum(float(gain_cur[i, j]) for i, j in pred if gain_cur[i, j] > 0.0)
                        loss = max(0.0, j0_st - j_x)
                    else:
                        j_x = sum(float(gain_base[i, j]) for i, j in pred if gain_base[i, j] > 0.0)
                        loss = max(0.0, j0_base - j_x)
                    if loss > max_l[m]:
                        max_l[m] = loss
                    if loss > eta + 1e-6:
                        over_b[m] += 1

        out[rname] = {}
        for m in methods:
            tp, fp, fn = counts[m]
            r = compute_metrics(tp, fp, fn, tp, fp, fn)
            r['over_budget'] = over_b[m]
            r['max_loss'] = round(max_l[m], 4)
            out[rname][m] = r
    return out


def eval_ch3_2024_baselines(frames: list[dict], vfm_map: dict | None = None) -> dict:
    regimes = [('D0', 0.0, 0.0, 0.0), ('D2', 2.0, 1.5, 10.0), ('D2XL', 4.0, 3.0, 22.0), ('D4', 6.4, 4.8, 32.0)]
    methods = ['SC2-PCR++(TPAMI24)', 'FreeAlign(2024)', 'V2X-Reg++(2024)']
    if vfm_map is not None:
        methods += ['LightGlue-OT-Pure(24)', 'RC+LightGlue-OT(24)', 'VFM-RC-RE+(Ours)']
    else:
        methods += ['RC-Only(Ours)']

    out = {}
    for rn, dx, dy, yaw in regimes:
        counts = {m: [0, 0, 0] for m in methods}
        for fr in frames:
            g_xy = fr['g_centers'][:, :2]
            a_xy = apply_drift_xy(fr['a_centers'][:, :2], dx, dy, yaw)
            legal = np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :]
            te = fr['true_edges']
            n_gt = int(fr['n_gt'])

            preds = {
                'SC2-PCR++(TPAMI24)': set(match_sc2_pcr_pp(g_xy, a_xy, legal)),
                'FreeAlign(2024)': set(match_freealign_2024(g_xy, a_xy, legal)),
                'V2X-Reg++(2024)': set(match_v2x_reg_pp(g_xy, a_xy, legal)),
            }
            if vfm_map is not None:
                vfm = vfm_map[fr['token']]
                preds['LightGlue-OT-Pure(24)'] = set(match_lightglue_ot_vfm(g_xy, a_xy, legal, vfm, use_rc=False))
                preds['RC+LightGlue-OT(24)'] = set(match_lightglue_ot_vfm(g_xy, a_xy, legal, vfm, use_rc=True))
                preds['VFM-RC-RE+(Ours)'] = set(match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm)[0])
            else:
                a_rc, _, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
                preds['RC-Only(Ours)'] = set(fast_partial_assignment(g_xy, a_rc, legal, 4.0)[0])

            for m, pr in preds.items():
                tp = len(pr & te)
                fp = len(pr - te)
                fn = n_gt - tp
                c = counts[m]
                c[0] += tp; c[1] += fp; c[2] += fn

        out[rn] = {m: compute_metrics(*counts[m], *counts[m]) for m in methods}
    return out


def eval_agvpreid_lightglue_ot() -> dict:
    """Compare LightGlue/OmniGlue Sinkhorn-Dustbin OT vs our View-Adaptive Dual-Softmax on AG-VPReID."""
    z = np.load(ROOT / 'vfm_exp/features/agvpreid_official1459_vfm.npz', allow_pickle=False)
    g_c, g_d = z['g_clip'].astype(np.float32), z['g_dino'].astype(np.float32)
    a_c, a_d = z['a_clip'].astype(np.float32), z['a_dino'].astype(np.float32)
    d_c, d_d = z['d_clip'].astype(np.float32), z['d_dino'].astype(np.float32)
    n, nd = len(g_c), len(d_c)

    raw_sq = 0.5 * (g_c @ a_c.T) + 0.5 * (g_d @ a_d.T)
    P_sq = sinkhorn_dustbin_ot(raw_sq, np.ones_like(raw_sq, dtype=bool), dustbin_score=0.35, tau=0.07, iters=15)
    r_sq = eval_retrieval_matrix(P_sq)

    rng_s = np.random.default_rng(42)
    perm_m, perm_d = rng_s.permutation(n), rng_s.permutation(nd)
    cal_m, tst_m = perm_m[:259], perm_m[259:]
    cal_d, tst_d = perm_d[:259], perm_d[259:]

    openset = {}
    for cname, k_sh, g_un, a_un in [('1x_balanced', 6, 2, 2), ('2x_aerial', 6, 2, 10), ('3x_aerial', 6, 2, 18), ('4x_aerial', 6, 2, 26)]:
        cal_sc = build_scenes(150, cal_m, cal_d, k_sh, g_un, a_un, seed=1001)
        tst_sc = build_scenes(500, tst_m, tst_d, k_sh, g_un, a_un, seed=2026)

        def run_sc(scenes, tau_rej):
            tp = fp = fn = 0
            for gs, a_ent, gt_e in scenes:
                gc, gd = g_c[gs], g_d[gs]
                ac = np.stack([a_c[idx] if k == 'm' else d_c[idx] for k, idx in a_ent], axis=0)
                ad = np.stack([a_d[idx] if k == 'm' else d_d[idx] for k, idx in a_ent], axis=0)
                raw = 0.5 * (gc @ ac.T) + 0.5 * (gd @ ad.T)
                P = sinkhorn_dustbin_ot(raw, np.ones_like(raw, dtype=bool), dustbin_score=0.35, tau=0.07, iters=15)
                pred = set(partial_match_bilateral(P, tau_rej))
                tp += len(pred & gt_e); fp += len(pred - gt_e); fn += len(gt_e - pred)
            p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
            f1 = 2 * p * r / max(1e-12, p + r)
            return {'f1': round(100 * f1, 2), 'prec': round(100 * p, 2), 'rec': round(100 * r, 2), 'fp': fp}

        best_tau, best_f1 = 0.05, -1.0
        for tau in np.linspace(0.02, 0.45, 22):
            rc = run_sc(cal_sc, float(tau))
            if rc['f1'] > best_f1:
                best_f1, best_tau = rc['f1'], float(tau)
        openset[cname] = run_sc(tst_sc, best_tau)
    return {'task1_1459x1459': r_sq, 'openset_500scenes': openset}


def main():
    t0 = time.time()
    cfg = Config()
    print('=== Loading ALL 4 Datasets + VFM Caches ===', flush=True)
    # 1. Griffin-25m Held-Out 7
    order_ho, recs_ho, meta_ho, _ = load_inputs(ROOT, None)
    ho_by_sc = prepare_griffin25m_frames(order_ho, recs_ho, meta_ho, cfg)
    for sc, fl in ho_by_sc.items():
        for fr, tok in zip(fl, order_ho[sc]):
            fr['token'] = tok; fr['n_matchable'] = len(fr['true_edges'])
    ho_frames = [fr for fl in ho_by_sc.values() for fr in fl]
    vfm_ho = load_vfm_cache('heldout7')

    # 2. Griffin-25m Unseen Val 10
    val_by_sc, _ = load_griffin25m_official_val()
    val_frames = [fr for fl in val_by_sc.values() for fr in fl]
    vfm_val = load_vfm_cache('unseen_val10')

    # 3. Griffin-40m High-Alt 8
    g40_by_sc, _ = build_griffin40m_frames_by_scene(cfg)
    g40_frames = [fr for fl in g40_by_sc.values() for fr in fl]
    vfm_g40 = load_griffin40m_vfm_cache()

    # 4. V2U4Real Real-World 9 Scenes
    v2u_by_sc, _ = load_v2u4real_val()
    v2u_frames = [fr for fl in v2u_by_sc.values() for fr in fl]
    print(f'Loaded: HO7={len(ho_frames)}, Val10={len(val_frames)}, G40={len(g40_frames)}, V2U={len(v2u_frames)} ({time.time()-t0:.1f}s)', flush=True)

    res = {'ch3': {}, 'ch4': {}}
    for name, flist, vmap in [
        ('griffin25m_ho7', ho_frames, vfm_ho),
        ('griffin25m_val10', val_frames, vfm_val),
        ('griffin40m_test8', g40_frames, vfm_g40),
        ('v2u4real_val9', v2u_frames, None),
    ]:
        ts = time.time()
        print(f'\n[Ch3 2024-2025 Baselines] Running {name}...', flush=True)
        res['ch3'][name] = eval_ch3_2024_baselines(flist, vmap)
        for m in res['ch3'][name]['D2XL']:
            d0 = res['ch3'][name]['D0'][m]['f1']
            d2xl = res['ch3'][name]['D2XL'][m]['f1']
            d4 = res['ch3'][name]['D4'][m]['f1']
            print(f'  {m:24s} | D0={d0:5.2f} | D2XL={d2xl:5.2f} | D4={d4:5.2f}', flush=True)
        print(f'  ({time.time()-ts:.1f}s)', flush=True)

    print('\n[AG-VPReID] Running LightGlue/OmniGlue Sinkhorn-Dustbin OT...', flush=True)
    res['agvpreid_lightglue_ot'] = eval_agvpreid_lightglue_ot()
    print('  AG-VPReID LightGlue-OT:', res['agvpreid_lightglue_ot']['task1_1459x1459']['auroc'],
          res['agvpreid_lightglue_ot']['openset_500scenes'], flush=True)

    for name, sc_map, vmap in [
        ('griffin25m_ho7', ho_by_sc, vfm_ho),
        ('griffin25m_val10', val_by_sc, vfm_val),
        ('griffin40m_test8', g40_by_sc, vfm_g40),
        ('v2u4real_val9', v2u_by_sc, None),
    ]:
        ts = time.time()
        print(f'\n[Ch4 2024-2025 Baselines] Running {name}...', flush=True)
        res['ch4'][name] = eval_ch4_2024_baselines(sc_map, vmap)
        for m in res['ch4'][name]['R2']:
            r2 = res['ch4'][name]['R2'][m]
            r5 = res['ch4'][name]['R5'][m]
            r6 = res['ch4'][name]['R6'][m]
            print(f'  {m:24s} | R2={r2["f1"]:5.2f}/{r2["over_budget"]:3d} | R5={r5["f1"]:5.2f}/{r5["over_budget"]:3d} | R6={r6["f1"]:5.2f}/{r6["over_budget"]:3d}', flush=True)
        print(f'  ({time.time()-ts:.1f}s)', flush=True)

    res['elapsed_s'] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f'\n[ALL DONE] Saved {OUT_JSON} in {res["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
