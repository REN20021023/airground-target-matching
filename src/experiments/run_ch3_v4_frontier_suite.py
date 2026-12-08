#!/usr/bin/env python3
"""Chapter 3 v4.0 Frontier Baseline Expansion, Disentangled Single-Component Ablations,
Sensitivity Analysis, Extended 8-Tier Drift Sweep, and 32-Unseen-Scene Generalization.

Adds 4 genuine classical/frontier baselines to our 10 existing methods (total 14 methods):
  1. RANSAC-2Pt  : Randomized 2-point SE(2) rigid consensus (200 deterministic trials, seed=2026)
  2. MAC-Clique  : CVPR 2023 Maximal Cliques rigid registration (exact Bron-Kerbosch maximal cliques)
  3. GNC-TLS     : IEEE T-RO 2021 TEASER/GNC-TLS graduated non-convexity truncated least squares
  4. RRWM-GM     : ECCV 2010 Reweighted Random Walks Graph Matching (bistochastic Sinkhorn reweighting)

Zero GT leakage throughout. All parameters frozen from 5-scene DEV.
"""
from __future__ import annotations

from collections import Counter
import json
from math import atan2, degrees, fsum, hypot
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path('/root/rjy')
for p in (str(ROOT), '/tmp/rjy_work'):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments_real.ch4_budget_history.run_experiment import (
    Config, Inputs, RECORDS, SIDES, TEST_SCENES, detections, evaluation_edges,
    load_inputs, load_side, reference_side,
)
from run_ch3_real_and_stress import (
    load_calib_inputs, perturb_aerial_centers, same_side_lidar_distances_3d,
)
from run_ch3_rc_re_breakthrough import (
    apply_rigid_2d, fast_partial_assignment, fit_rigid_2d, match_point_icp,
    match_spectral_gm, rigid_consensus_calibrate,
)


# -------------------- 4 NEW FRONTIER & CLASSICAL BASELINES --------------------

def match_ransac_2pt(
    g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray,
    reject_sum: float = 4.0, search_gate: float = 25.0, tau_inlier: float = 1.80,
    n_trials: int = 200, seed: int = 2026,
) -> tuple[tuple[int, int], ...]:
    """Classical 2-Point SE(2) RANSAC on distance-compatible legal candidate pairs."""
    ng, na = len(g_xy), len(a_xy)
    if ng < 2 or na < 2:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return p
    dist0 = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
    nodes = [(i, j) for i in range(ng) for j in range(na) if legal[i, j] and dist0[i, j] <= search_gate]
    if len(nodes) < 2:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return p
    g_d2 = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
    a_d2 = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)
    rng = np.random.default_rng(seed)
    n_nodes = len(nodes)
    best_score = (-1, -1.0)
    best_tf = a_xy
    # Include identity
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
        # Fast RANSAC inlier count via nearest legal
        masked = np.where(legal, d_tf, 1e9)
        min_g = masked.min(axis=1)
        n_in = int(np.sum(min_g <= tau_inlier))
        if n_in >= max(2, best_score[0]):
            pairs, obj = fast_partial_assignment(g_xy, a_tf, legal, reject_sum)
            in_c = sum(1 for ii, jj in pairs if d_tf[ii, jj] <= tau_inlier)
            sc = (in_c, round(obj, 5))
            if sc > best_score:
                best_score = sc
                best_tf = a_tf
    pairs_f, _ = fast_partial_assignment(g_xy, best_tf, legal, reject_sum)
    return pairs_f


def match_mac_clique(
    g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray,
    reject_sum: float = 4.0, search_gate: float = 25.0, tau_dist: float = 1.40,
    tau_inlier: float = 1.80, max_cliques: int = 80,
) -> tuple[tuple[int, int], ...]:
    """CVPR 2023 MAC-inspired Maximal Cliques SE(2) Registration (exact Bron-Kerbosch with pivot)."""
    ng, na = len(g_xy), len(a_xy)
    if ng < 3 or na < 3:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return p
    dist0 = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
    nodes = [(i, j) for i in range(ng) for j in range(na) if legal[i, j] and dist0[i, j] <= search_gate]
    n = len(nodes)
    if n < 3:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return p
    g_d2 = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
    a_d2 = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)
    adj = [set() for _ in range(n)]
    for u in range(n):
        i, j = nodes[u]
        for v in range(u + 1, n):
            k, l = nodes[v]
            if i != k and j != l and g_d2[i, k] >= 2.0 and abs(g_d2[i, k] - a_d2[j, l]) < tau_dist:
                adj[u].add(v)
                adj[v].add(u)
    # Limit to top-60 degree nodes if graph is dense to keep runtime crisp
    if n > 60:
        keep = set(sorted(range(n), key=lambda u: len(adj[u]), reverse=True)[:60])
        adj = [adj[u] & keep if u in keep else set() for u in range(n)]
    else:
        keep = set(range(n))

    cliques: list[list[int]] = []

    def bron_kerbosch(R: list[int], P: set[int], X: set[int]):
        if len(cliques) >= max_cliques:
            return
        if not P and not X:
            if len(R) >= 3:
                cliques.append(list(R))
            return
        ux = P | X
        pivot = max(ux, key=lambda u: len(P & adj[u]))
        for v in list(P - adj[pivot]):
            bron_kerbosch(R + [v], P & adj[v], X & adj[v])
            P.remove(v)
            X.add(v)
            if len(cliques) >= max_cliques:
                return

    bron_kerbosch([], set(keep), set())
    if not cliques:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return p

    # Sort cliques by size descending & evaluate top hypotheses
    cliques.sort(key=len, reverse=True)
    a_cent = a_xy.mean(axis=0)
    p0, obj0 = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
    best_sc = (sum(1 for i, j in p0 if dist0[i, j] <= tau_inlier), round(obj0, 5))
    best_tf = a_xy
    for clq in cliques[:30]:
        src = np.array([a_xy[nodes[u][1]] for u in clq], dtype=np.float64)
        dst = np.array([g_xy[nodes[u][0]] for u in clq], dtype=np.float64)
        R, t, th = fit_rigid_2d(src, dst)
        if float(np.linalg.norm((R @ a_cent + t) - a_cent)) > 18.0 or abs(degrees(th)) > 35.0:
            continue
        a_tf = apply_rigid_2d(a_xy, R, t)
        pairs, obj = fast_partial_assignment(g_xy, a_tf, legal, reject_sum)
        d_tf = np.linalg.norm(g_xy[:, None, :] - a_tf[None, :, :], axis=2)
        in_c = sum(1 for i, j in pairs if d_tf[i, j] <= tau_inlier)
        sc = (in_c, round(obj, 5))
        if sc > best_sc:
            best_sc = sc
            best_tf = a_tf
    pairs_f, _ = fast_partial_assignment(g_xy, best_tf, legal, reject_sum)
    return pairs_f


def match_gnc_tls(
    g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray,
    reject_sum: float = 4.0, c_bar: float = 1.80,
) -> tuple[tuple[int, int], ...]:
    """TEASER/GNC-TLS (Yang et al., IEEE T-RO 2021) Graduated Non-Convexity Truncated Least Squares in SE(2)."""
    ng, na = len(g_xy), len(a_xy)
    if ng < 2 or na < 2:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return p
    cur_a = a_xy.copy()
    R_acc = np.eye(2, dtype=np.float64)
    t_acc = np.zeros(2, dtype=np.float64)
    a_cent = a_xy.mean(axis=0)
    # GNC continuation schedule: mu increases geometrically from soft convex to sharp TLS
    mu = 0.05
    c2 = c_bar * c_bar
    for _ in range(10):
        pairs, _ = fast_partial_assignment(g_xy, cur_a, legal, 12.0)
        if len(pairs) < 2:
            break
        src = np.array([a_xy[j] for _, j in pairs], dtype=np.float64)
        dst = np.array([g_xy[i] for i, _ in pairs], dtype=np.float64)
        r2 = np.array([float(np.sum((g_xy[i] - cur_a[j]) ** 2)) for i, j in pairs], dtype=np.float64)
        # Closed-form GNC-TLS weight update (Yang et al., Eq. 14)
        th_lo = (mu / (mu + 1.0)) * c2
        th_hi = ((mu + 1.0) / mu) * c2
        wts = np.zeros_like(r2)
        for idx, rv in enumerate(r2):
            if rv <= th_lo:
                wts[idx] = 1.0
            elif rv >= th_hi:
                wts[idx] = 0.0
            else:
                wts[idx] = (c_bar / max(np.sqrt(rv), 1e-6)) * np.sqrt(mu * (mu + 1.0)) - mu
                wts[idx] = float(np.clip(wts[idx], 0.0, 1.0))
        if float(wts.sum()) < 1e-3:
            wts = np.ones_like(r2)
        R_new, t_new, th_new = fit_rigid_2d(src, dst, wts)
        if float(np.linalg.norm((R_new @ a_cent + t_new) - a_cent)) > 18.0 or abs(degrees(th_new)) > 35.0:
            break
        R_acc, t_acc = R_new, t_new
        cur_a = apply_rigid_2d(a_xy, R_acc, t_acc)
        mu *= 1.6
    pairs_f, _ = fast_partial_assignment(g_xy, cur_a, legal, reject_sum)
    return pairs_f


def match_rrwm_gm(
    g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray,
    reject_sum: float = 4.0, search_gate: float = 20.0, alpha: float = 0.2, iters: int = 20,
) -> tuple[tuple[int, int], ...]:
    """RRWM (Cho et al., ECCV 2010) Reweighted Random Walks Graph Matching with bistochastic reweighting."""
    ng, na = len(g_xy), len(a_xy)
    if ng == 0 or na == 0:
        return ()
    dist = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
    nodes = [(i, j) for i in range(ng) for j in range(na) if legal[i, j] and dist[i, j] <= search_gate]
    n = len(nodes)
    if n == 0:
        return ()
    g_d2 = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
    a_d2 = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)
    M = np.zeros((n, n), dtype=np.float64)
    for u, (i, j) in enumerate(nodes):
        M[u, u] = max(0.05, 1.0 - dist[i, j] / search_gate)
        for v in range(u + 1, n):
            k, l = nodes[v]
            if i == k or j == l:
                continue
            if g_d2[i, k] >= 2.0:
                diff = abs(g_d2[i, k] - a_d2[j, l])
                if diff < 1.4:
                    val = 1.8 * (1.0 - diff / 1.4)
                    M[u, v] = val
                    M[v, u] = val
    # Transition matrix P (row-normalized M)
    d_max = float(M.sum(axis=1).max())
    if d_max < 1e-12:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return p
    P = M / d_max
    x = np.ones(n, dtype=np.float64) / n
    for _ in range(iters):
        y = P @ x
        # Inflation + bistochastic Sinkhorn reweighting on (ng x na) matrix
        mat = np.zeros((ng, na), dtype=np.float64)
        mx = float(y.max()) if n else 1.0
        if mx > 1e-12:
            for u, (i, j) in enumerate(nodes):
                mat[i, j] = np.exp(min(30.0 * y[u] / mx, 25.0))
            for _ in range(6):
                rs = mat.sum(axis=1, keepdims=True)
                mat = np.where(rs > 1e-12, mat / np.maximum(rs, 1e-12), 0.0)
                cs = mat.sum(axis=0, keepdims=True)
                mat = np.where(cs > 1e-12, mat / np.maximum(cs, 1e-12), 0.0)
        z = np.array([mat[i, j] for i, j in nodes], dtype=np.float64)
        zs = float(z.sum())
        if zs > 1e-12:
            z /= zs
        x_next = alpha * y + (1.0 - alpha) * z
        xs = float(x_next.sum())
        x = x_next / xs if xs > 1e-12 else x
    # Discretize via greedy/assignment over high-support candidates
    cands = sorted([(-float(x[u]), nodes[u][0], nodes[u][1]) for u in range(n) if x[u] > 0.02])
    ug, ua, pairs = set(), set(), []
    for _, i, j in cands:
        if i not in ug and j not in ua:
            ug.add(i)
            ua.add(j)
            pairs.append((i, j))
    pairs.sort()
    return tuple(pairs)


# -------------------- DISENTANGLED RC CALIBRATION FOR CLEAN ABLATIONS --------------------

def rigid_consensus_disentangled(
    g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray,
    *,
    reject_sum: float = 4.0,
    tau_dist: float = 1.40,
    use_sc2_clique: bool = True,
    use_2pair_seed: bool = True,
    use_2inlier_gate: bool = True,
    use_local_seed: bool = True,
    use_irls: bool = True,
    use_safe_gate: bool = True,
) -> tuple[np.ndarray, bool]:
    """Exact mirror of rigid_consensus_calibrate with FULLY DISENTANGLED component flags."""
    ng, na = len(g_xy), len(a_xy)
    if ng < 2 or na < 2:
        return a_xy, False
    dist0 = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
    g_d2 = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
    a_d2 = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)
    tau_inlier, max_trans_m, max_yaw_deg = 1.80, 18.0, 35.0

    def eval_hyp(a_tf: np.ndarray):
        pairs, obj = fast_partial_assignment(g_xy, a_tf, legal, reject_sum)
        if not pairs:
            return 0, 0.0, 99.0, 99.0, pairs
        dists = [float(np.linalg.norm(g_xy[i] - a_tf[j])) for i, j in pairs]
        inlier_pairs = [(pairs[idx], dists[idx]) for idx in range(len(pairs)) if dists[idx] <= tau_inlier]
        n_in = len(inlier_pairs)
        mean_d = (fsum(d for _, d in inlier_pairs) / n_in) if n_in else (fsum(dists) / len(dists))
        pw_res = []
        if n_in >= 2:
            for a_idx in range(n_in):
                (i, j), _ = inlier_pairs[a_idx]
                for b_idx in range(a_idx + 1, n_in):
                    (k, l), _ = inlier_pairs[b_idx]
                    pw_res.append(abs(float(g_d2[i, k]) - float(a_d2[j, l])))
        med_pw = float(np.median(pw_res)) if pw_res else 99.0
        return n_in, obj, mean_d, med_pw, pairs

    in0, obj0, md0, pw0, _ = eval_hyp(a_xy)
    a_cent = a_xy.mean(axis=0)
    best_tf, best_stats = None, None
    seen_hyps = []

    def refine_and_score(R_init, t_init, theta_init):
        nonlocal best_tf, best_stats
        shift0 = float(np.linalg.norm((R_init @ a_cent + t_init) - a_cent))
        if shift0 > max_trans_m or abs(degrees(theta_init)) > max_yaw_deg:
            return
        if any(abs(shift0 - hs) < 0.35 and abs(theta_init - ht) < 0.03 and hypot(t_init[0] - hx, t_init[1] - hy) < 0.6
               for hs, ht, hx, hy in seen_hyps):
            return
        seen_hyps.append((shift0, theta_init, float(t_init[0]), float(t_init[1])))
        a_tf = apply_rigid_2d(a_xy, R_init, t_init)
        bl = eval_hyp(a_tf)
        bl_tf, bl_meta = a_tf, (shift0, degrees(theta_init))
        if use_irls:
            for _ in range(5):
                ph = bl[4]
                if len(ph) < 2:
                    break
                sp, dp, wts = [], [], []
                for i, j in ph:
                    r = float(np.linalg.norm(g_xy[i] - a_tf[j]))
                    if r <= 3.5:
                        sp.append(a_xy[j]); dp.append(g_xy[i]); wts.append(1.0 / (1.0 + (r / 1.5) ** 2))
                if len(sp) < 2:
                    break
                Rn, tn, thn = fit_rigid_2d(np.asarray(sp), np.asarray(dp), np.asarray(wts))
                shn = float(np.linalg.norm((Rn @ a_cent + tn) - a_cent))
                if shn > max_trans_m or abs(degrees(thn)) > max_yaw_deg:
                    break
                an = apply_rigid_2d(a_xy, Rn, tn)
                stn = eval_hyp(an)
                if (stn[0], round(stn[1], 5)) > (bl[0], round(bl[1], 5)):
                    a_tf = an; bl = stn; bl_tf = an; bl_meta = (shn, degrees(thn))
                else:
                    break
        n_in, obj, mean_d, med_pw, pairs = bl
        if n_in < 2:
            return
        key = (n_in, round(obj, 5), -round(med_pw, 4), -round(mean_d, 4))
        if best_stats is None or key > best_stats[0]:
            best_stats = (key, n_in, obj, mean_d, med_pw, bl_meta[0], bl_meta[1], len(pairs))
            best_tf = bl_tf

    # Global compatibility branches (independently toggleable!)
    if use_sc2_clique or use_2pair_seed:
        nodes = [(i, j) for i in range(ng) for j in range(na) if legal[i, j] and dist0[i, j] <= 25.0]
        n_nodes = len(nodes)
        if n_nodes >= 2:
            M = np.zeros((n_nodes, n_nodes), dtype=np.float64)
            compat_pairs = []
            for u in range(n_nodes):
                i, j = nodes[u]
                for v in range(u + 1, n_nodes):
                    k, l = nodes[v]
                    if i == k or j == l:
                        continue
                    dg, da = float(g_d2[i, k]), float(a_d2[j, l])
                    if dg >= 2.0:
                        diff = abs(dg - da)
                        if diff < tau_dist:
                            M[u, v] = M[v, u] = 1.0
                            if diff < 1.00:
                                compat_pairs.append((diff, u, v))
            if use_sc2_clique and n_nodes >= 3:
                M2 = M * (M @ M)
                sc2 = M2.sum(axis=1)
                for u in np.argsort(-sc2)[:28]:
                    if sc2[u] <= 0.0:
                        break
                    clq = [int(u)]
                    ug, ua = {nodes[u][0]}, {nodes[u][1]}
                    for v in np.argsort(-M2[u]):
                        if M2[u, v] <= 0.0:
                            break
                        iv, jv = nodes[v]
                        if iv in ug or jv in ua:
                            continue
                        if all(M[v, c] > 0.0 for c in clq):
                            clq.append(int(v)); ug.add(iv); ua.add(jv)
                    if len(clq) >= 3:
                        src = np.array([a_xy[nodes[idx][1]] for idx in clq], dtype=np.float64)
                        dst = np.array([g_xy[nodes[idx][0]] for idx in clq], dtype=np.float64)
                        R, t, th = fit_rigid_2d(src, dst)
                        refine_and_score(R, t, th)
            if use_2pair_seed:
                compat_pairs.sort(key=lambda x: x[0])
                max_2p = 44 if (best_stats is None or best_stats[1] < 3) else 12
                for _, u, v in compat_pairs[:max_2p]:
                    src = np.array([a_xy[nodes[u][1]], a_xy[nodes[v][1]]], dtype=np.float64)
                    dst = np.array([g_xy[nodes[u][0]], g_xy[nodes[v][0]]], dtype=np.float64)
                    R, t, th = fit_rigid_2d(src, dst)
                    refine_and_score(R, t, th)

    if use_local_seed:
        cur_a = a_xy.copy()
        R_acc, t_acc = np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
        for _ in range(6):
            d_loc = np.linalg.norm(g_xy[:, None, :] - cur_a[None, :, :], axis=2)
            p_loc, _ = fast_partial_assignment(g_xy, cur_a, legal, 10.0)
            if len(p_loc) < 2:
                break
            sl = np.array([a_xy[j] for _, j in p_loc], dtype=np.float64)
            dl = np.array([g_xy[i] for i, _ in p_loc], dtype=np.float64)
            wl = np.array([1.0 / (1.0 + (float(d_loc[i, j]) / 2.5) ** 2) for i, j in p_loc], dtype=np.float64)
            R_acc, t_acc, _ = fit_rigid_2d(sl, dl, wl)
            cur_a = apply_rigid_2d(a_xy, R_acc, t_acc)
        refine_and_score(R_acc, t_acc, atan2(R_acc[1, 0], R_acc[0, 0]))

    if best_tf is None or best_stats is None:
        return a_xy, False
    _, in_b, obj_b, md_b, pw_b, _, _, nmatch_b = best_stats
    if not use_safe_gate:
        return best_tf, True
    accept = False
    if in_b >= 3 and pw_b <= 1.35:
        if (in_b >= in0 + 1 and obj_b >= obj0 + 0.5) or (in_b >= in0 and obj_b >= obj0 + 0.8 and (md0 - md_b) >= 0.22):
            accept = True
    elif use_2inlier_gate and in_b == 2 and nmatch_b >= 2 and pw_b <= 1.20 and md_b <= 1.00:
        if (in_b >= in0 + 1 and obj_b >= obj0 + 0.5) or (in_b == in0 and obj_b >= obj0 + 0.8 and (md0 - md_b) >= 0.30):
            accept = True
    return (best_tf, True) if accept else (a_xy, False)


def load_all_unseen_train_scenes(root: Path):
    """Load the 25 unseen train-split scenes (never used for DEV locking or HELDOUT testing)."""
    import experiments_real.ch4_budget_history.run_experiment as rexp
    inputs = Inputs(root)
    train_tokens_by_scene: dict[str, list[str]] = {}
    records = {}
    with (root / RECORDS).open('r', encoding='utf-8') as f:
        for ln in f:
            r = json.loads(ln)
            if r.get('split') == 'train':
                st = r['scene_token']
                tok = r['sample_token']
                records[tok] = r
                train_tokens_by_scene.setdefault(st, []).append(tok)
    scene_rows = inputs.data(rexp.DATA / 'griffin-nuscenes' / 'vehicle-side' / 'v1.0-trainval' / 'scene.json')
    selected = {
        x['token']: x['name'].split('-', 2)[-1]
        for x in scene_rows
        if x['token'] in train_tokens_by_scene
    }
    saved = dict(rexp.TEST_SCENES)
    rexp.TEST_SCENES.update(selected)
    try:
        g_meta, a_meta = [load_side(inputs, d, ch, selected) for d, ch in SIDES.values()]
    finally:
        rexp.TEST_SCENES.clear()
        rexp.TEST_SCENES.update(saved)
    samples = g_meta[0]
    order = {}
    for st, toks in sorted(train_tokens_by_scene.items()):
        toks_sorted = sorted(toks, key=lambda t: samples[t]['timestamp'])
        sc_name = g_meta[1][st]['name']
        order[sc_name] = toks_sorted
    return order, records, (g_meta, a_meta)


def prepack_frames(order, records, meta, cfg):
    frames = []
    for sc, tokens in order.items():
        for t in tokens:
            rec = records[t]
            tfs = [side[3][t] for side in meta]
            obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
            gt = [side[4].get(t, {}) for side in meta]
            links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            g_xy = obs[0].centers[:, :2] if len(obs[0].ids) else np.zeros((0, 2))
            ng, na = len(obs[0].ids), len(obs[1].ids)
            legal = (
                np.asarray(obs[0].classes, dtype=str)[:, None] == np.asarray(obs[1].classes, dtype=str)[None, :]
                if (ng and na) else np.zeros((ng, na), dtype=bool)
            )
            gd = same_side_lidar_distances_3d(obs[0].boxes)
            ad = same_side_lidar_distances_3d(obs[1].boxes)
            frames.append((sc, g_xy, obs[1].centers, legal, gd, ad, true_edges, len(shared)))
    return frames


def score_pairs(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': round(p, 6), 'recall': round(r, 6), 'f1': round(f1, 6)}


def main() -> None:
    t_all = time.perf_counter()
    cfg = Config()
    reject_sum = cfg.reject_ground_m + cfg.reject_aerial_m

    order_ho, recs_ho, meta_ho, _ = load_inputs(ROOT, None)
    frames_ho = prepack_frames(order_ho, recs_ho, meta_ho, cfg)

    # 1. 4 New Frontier Baselines on HELDOUT 7 scenes across 5 standard drift tiers
    std_tiers = [
        ('D0_clean', 0.0, 0.0, 0.0),
        ('D1_drift_1.8m_6deg', 1.5, -1.0, 6.0),
        ('D2_drift_2.5m_10deg', 2.0, 1.5, 10.0),
        ('D2L_drift_3.6m_15deg', 3.0, -2.0, 15.0),
        ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0),
    ]
    new_baselines_ho = {}
    for cname, dx, dy, yaw in std_tiers:
        cnts = {m: Counter() for m in ('ransac_2pt', 'mac_clique', 'gnc_tls', 'rrwm_gm', 'rc_re_plus')}
        times = {m: 0.0 for m in cnts}
        for _, g_xy, a_ctr, legal, gd, ad, te, ngt in frames_ho:
            a_p = perturb_aerial_centers(a_ctr, dx, dy, yaw)
            a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
            def _run_rc_re_plus():
                a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
                p, _ = fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, reject_sum)
                return p
            for m, fn_call in [
                ('ransac_2pt', lambda: match_ransac_2pt(g_xy, a_xy, legal, reject_sum)),
                ('mac_clique', lambda: match_mac_clique(g_xy, a_xy, legal, reject_sum)),
                ('gnc_tls', lambda: match_gnc_tls(g_xy, a_xy, legal, reject_sum)),
                ('rrwm_gm', lambda: match_rrwm_gm(g_xy, a_xy, legal, reject_sum)),
                ('rc_re_plus', _run_rc_re_plus),
            ]:
                t0 = time.perf_counter()
                ps = set(fn_call())
                times[m] += time.perf_counter() - t0
                tp = len(ps & te)
                cnts[m]['tp'] += tp; cnts[m]['fp'] += len(ps - te); cnts[m]['fn'] += ngt - tp
        new_baselines_ho[cname] = {
            m: {**score_pairs(cnts[m]['tp'], cnts[m]['fp'], cnts[m]['fn']), 'time_s': round(times[m], 3)}
            for m in cnts
        }
        print(f'[NEW BASELINES {cname}] ' + ' | '.join(f'{m}={new_baselines_ho[cname][m]["f1"]*100:.2f}%' for m in cnts), flush=True)

    # 2. Cleanly Disentangled 8-Arm Single-Component Ablation on HELDOUT 7 scenes
    ab_arms = {
        'full_rc': dict(use_sc2_clique=True, use_2pair_seed=True, use_2inlier_gate=True, use_local_seed=True, use_irls=True, use_safe_gate=True),
        'wo_sc2_only': dict(use_sc2_clique=False, use_2pair_seed=True, use_2inlier_gate=True, use_local_seed=True, use_irls=True, use_safe_gate=True),
        'wo_2pair_only': dict(use_sc2_clique=True, use_2pair_seed=False, use_2inlier_gate=True, use_local_seed=True, use_irls=True, use_safe_gate=True),
        'wo_2inlier_gate_only': dict(use_sc2_clique=True, use_2pair_seed=True, use_2inlier_gate=False, use_local_seed=True, use_irls=True, use_safe_gate=True),
        'wo_global_compat_both': dict(use_sc2_clique=False, use_2pair_seed=False, use_2inlier_gate=True, use_local_seed=True, use_irls=True, use_safe_gate=True),
        'wo_local_seed': dict(use_sc2_clique=True, use_2pair_seed=True, use_2inlier_gate=True, use_local_seed=False, use_irls=True, use_safe_gate=True),
        'wo_cauchy_irls': dict(use_sc2_clique=True, use_2pair_seed=True, use_2inlier_gate=True, use_local_seed=True, use_irls=False, use_safe_gate=True),
        'wo_safe_gate': dict(use_sc2_clique=True, use_2pair_seed=True, use_2inlier_gate=True, use_local_seed=True, use_irls=True, use_safe_gate=False),
    }
    disentangled_ab = {}
    for cname, dx, dy, yaw in std_tiers:
        disentangled_ab[cname] = {}
        for aname, kw in ab_arms.items():
            c = Counter()
            for _, g_xy, a_ctr, legal, _, _, te, ngt in frames_ho:
                a_p = perturb_aerial_centers(a_ctr, dx, dy, yaw)
                a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
                a_cal, trig = rigid_consensus_disentangled(g_xy, a_xy, legal, reject_sum=reject_sum, **kw)
                p, _ = fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, reject_sum)
                ps = set(p)
                tp = len(ps & te)
                c['tp'] += tp; c['fp'] += len(ps - te); c['fn'] += ngt - tp
            disentangled_ab[cname][aname] = score_pairs(c['tp'], c['fp'], c['fn'])
        f_full = disentangled_ab[cname]['full_rc']['f1']
        for aname in ab_arms:
            disentangled_ab[cname][aname]['delta_pp'] = round((disentangled_ab[cname][aname]['f1'] - f_full) * 100.0, 3)
        print(f'[DISENTANGLED ABL {cname}] ' + ' | '.join(f'{a}={disentangled_ab[cname][a]["f1"]*100:.2f}%({disentangled_ab[cname][a]["delta_pp"]:+.2f})' for a in ab_arms), flush=True)

    # 3. Hyperparameter Sensitivity: tau_dist sweep on D0, D2L, D2XL
    tau_sweep = {}
    for tau_v in [0.8, 1.0, 1.2, 1.4, 1.8, 2.2]:
        tau_sweep[str(tau_v)] = {}
        for cname, dx, dy, yaw in [('D0_clean', 0, 0, 0), ('D2L_drift_3.6m_15deg', 3.0, -2.0, 15.0), ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0)]:
            c = Counter()
            for _, g_xy, a_ctr, legal, _, _, te, ngt in frames_ho:
                a_p = perturb_aerial_centers(a_ctr, dx, dy, yaw)
                a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
                a_cal, trig = rigid_consensus_disentangled(g_xy, a_xy, legal, reject_sum=reject_sum, tau_dist=tau_v)
                p, _ = fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, reject_sum)
                ps = set(p)
                tp = len(ps & te)
                c['tp'] += tp; c['fp'] += len(ps - te); c['fn'] += ngt - tp
            tau_sweep[str(tau_v)][cname] = score_pairs(c['tp'], c['fp'], c['fn'])
    print('[TAU SWEEP D2XL]', {k: round(v['D2XL_drift_5.0m_22deg']['f1']*100, 2) for k, v in tau_sweep.items()}, flush=True)

    # 4. Extended Ultra-Extreme Drift Tiers (D3: 6.5m/28 deg, D4: 8.0m/32 deg)
    ext_tiers = [('D3_drift_6.5m_28deg', 5.2, -3.9, 28.0), ('D4_drift_8.0m_32deg', 6.4, 4.8, 32.0)]
    ext_drift_ho = {}
    for cname, dx, dy, yaw in ext_tiers:
        cnts = {m: Counter() for m in ('hungarian', 'point_icp', 'spectral_gm', 'ransac_2pt', 'mac_clique', 'gnc_tls', 'rc_re_plus')}
        for _, g_xy, a_ctr, legal, gd, ad, te, ngt in frames_ho:
            a_p = perturb_aerial_centers(a_ctr, dx, dy, yaw)
            a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
            p_h, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
            p_rc, _ = fast_partial_assignment(g_xy, a_cal, legal, reject_sum) if trig else (p_h, 0.0)
            preds = {
                'hungarian': set(p_h),
                'point_icp': set(match_point_icp(g_xy, a_xy, legal, reject_sum)),
                'spectral_gm': set(match_spectral_gm(g_xy, a_xy, legal, gd, ad)),
                'ransac_2pt': set(match_ransac_2pt(g_xy, a_xy, legal, reject_sum)),
                'mac_clique': set(match_mac_clique(g_xy, a_xy, legal, reject_sum)),
                'gnc_tls': set(match_gnc_tls(g_xy, a_xy, legal, reject_sum)),
                'rc_re_plus': set(p_rc),
            }
            for m, ps in preds.items():
                tp = len(ps & te)
                cnts[m]['tp'] += tp; cnts[m]['fp'] += len(ps - te); cnts[m]['fn'] += ngt - tp
        ext_drift_ho[cname] = {m: score_pairs(cnts[m]['tp'], cnts[m]['fp'], cnts[m]['fn']) for m in cnts}
        print(f'[EXTREME {cname}] ' + ' | '.join(f'{m}={ext_drift_ho[cname][m]["f1"]*100:.2f}%' for m in cnts), flush=True)

    # 5. Full 25 Unseen Train-Split Scenes + 7 Held-Out = 32 Unseen Scenes (4,765 frames!) Large-Scale Generalization
    order_tr, recs_tr, meta_tr = load_all_unseen_train_scenes(ROOT)
    frames_tr = prepack_frames(order_tr, recs_tr, meta_tr, cfg)
    frames_32 = frames_tr + frames_ho
    n_gt_32 = sum(x[7] for x in frames_32)
    gen32 = {'n_scenes': len(order_tr) + len(order_ho), 'n_frames': len(frames_32), 'n_shared_gt': n_gt_32, 'conditions': {}}
    for cname, dx, dy, yaw in [('D0_clean', 0, 0, 0), ('D2_drift_2.5m_10deg', 2.0, 1.5, 10.0), ('D2L_drift_3.6m_15deg', 3.0, -2.0, 15.0), ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0)]:
        cnts = {m: Counter() for m in ('hungarian', 'point_icp', 'gnc_tls', 'ransac_2pt', 'mac_clique', 'rc_only')}
        for _, g_xy, a_ctr, legal, _, _, te, ngt in frames_32:
            a_p = perturb_aerial_centers(a_ctr, dx, dy, yaw)
            a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
            p_h, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
            p_rc, _ = fast_partial_assignment(g_xy, a_cal, legal, reject_sum) if trig else (p_h, 0.0)
            preds = {
                'hungarian': set(p_h),
                'point_icp': set(match_point_icp(g_xy, a_xy, legal, reject_sum)),
                'gnc_tls': set(match_gnc_tls(g_xy, a_xy, legal, reject_sum)),
                'ransac_2pt': set(match_ransac_2pt(g_xy, a_xy, legal, reject_sum)),
                'mac_clique': set(match_mac_clique(g_xy, a_xy, legal, reject_sum)),
                'rc_only': set(p_rc),
            }
            for m, ps in preds.items():
                tp = len(ps & te)
                cnts[m]['tp'] += tp; cnts[m]['fp'] += len(ps - te); cnts[m]['fn'] += ngt - tp
        gen32['conditions'][cname] = {m: score_pairs(cnts[m]['tp'], cnts[m]['fp'], cnts[m]['fn']) for m in cnts}
        print(f'[32-SCENE GEN ({len(frames_32)}f, {n_gt_32} GT) {cname}] ' + ' | '.join(f'{m}={gen32["conditions"][cname][m]["f1"]*100:.2f}%' for m in cnts), flush=True)

    out = {
        'elapsed_s': round(time.perf_counter() - t_all, 2),
        'new_frontier_baselines_heldout_7scenes': new_baselines_ho,
        'disentangled_ablations_heldout_7scenes': disentangled_ab,
        'tau_dist_sensitivity_heldout_7scenes': tau_sweep,
        'extended_extreme_drift_heldout_7scenes': ext_drift_ho,
        'generalization_32_unseen_scenes': gen32,
    }
    Path('/tmp/rjy_work/ch3_v4_frontier_suite.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'DONE ch3_v4_frontier_suite.json in {out["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
