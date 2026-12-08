#!/usr/bin/env python3
"""Multi-Architecture, Multi-Task Vision Foundation Model (OpenCLIP ViT-B/32 + DINOv2 ViT-S/14)
Cross-View Multi-Object Alignment Experiment Suite on Griffin-25m:
  - Split 1: 5-scene DEV (745 frames) -> diagnostic & hyperparameter selection ONLY (zero test leakage)
  - Split 2: 7-scene HELD-OUT TEST (1,043 frames, 8,330 GT) -> locked evaluation
  - Split 3: 10-scene OFFICIAL UNSEEN VAL (1,490 frames, ZERO detector training overlap) -> zero-shot transfer

Tests 4 tasks simultaneously:
  Task 0: Frozen VFM Cross-View Discrimination Diagnostic (CLIP vs DINOv2 vs Dual-VFM, Raw Cosine vs Dual-Softmax AUROC)
  Task 1: Single-Frame Multi-Architecture Comparison across 7 drift levels (D0..D4) on Held-Out 7 & Unseen Val 10
  Task 2: Topology-Strength Stratified Evaluation (Sparse/Weak <=2 vs Medium 3-5 vs Dense >=6 co-visible)
  Task 3: Full Component & Backbone Ablation Study (CLIP-only, DINOv2-only, Dual-VFM, w/o Dual-Softmax, Arch-A/B/C/D)
  Task 4: Ch3 (VFM-RC-RE+) -> Ch4 (Budget-ST-RC+) End-to-End Sequential Coupling across R0/R1/R2/R3/R5/R6 (0 violations)
"""
from __future__ import annotations

from collections import defaultdict
import json
from math import atan2, cos, degrees, fsum, hypot, radians, sin
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path('/root/rjy')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/tmp/rjy_work')

from experiments_real.ch4_budget_history.run_experiment import (  # noqa: E402
    Config, load_inputs,
)
from run_ch3_real_and_stress import load_calib_inputs, perturb_aerial_centers  # noqa: E402
from run_ch3_rc_re_breakthrough import (  # noqa: E402
    apply_rigid_2d, fast_partial_assignment, fit_rigid_2d, rigid_consensus_calibrate,
)
from run_v5_ch3_ch4_calibrated_showdown import (  # noqa: E402
    prepare_griffin25m_frames,
)
from run_v6_comprehensive_audit_suite import load_griffin25m_official_val  # noqa: E402

FEAT_DIR = ROOT / 'vfm_exp/features'
OUT_JSON = ROOT / 'vfm_exp/vfm_multitask_results.json'

DRIFT_REGIMES = [
    ('D0',   0.0,  0.0,  0.0),
    ('D1',   1.5, -1.0,  6.0),
    ('D2',   2.0,  1.5, 10.0),
    ('D2L',  3.0, -2.0, 15.0),
    ('D2XL', 4.0,  3.0, 22.0),
    ('D3',   4.8,  3.6, 26.0),
    ('D4',   6.4,  4.8, 32.0),
]


def load_vfm_cache(split_name: str) -> dict[str, dict]:
    npz = np.load(FEAT_DIR / f'griffin25m_{split_name}_vfm.npz', allow_pickle=True)
    has_dino = 'ground_dino' in npz.files
    g_toks = npz['ground_tokens']
    g_off = npz['ground_offsets']
    a_off = npz['aerial_offsets']
    g_val = npz['ground_valid'].astype(bool)
    a_val = npz['aerial_valid'].astype(bool)
    g_clip = npz['ground_clip'].astype(np.float32)
    a_clip = npz['aerial_clip'].astype(np.float32)
    g_areas = npz['ground_areas'].astype(np.float32)
    a_areas = npz['aerial_areas'].astype(np.float32)
    g_dino = npz['ground_dino'].astype(np.float32) if has_dino else None
    a_dino = npz['aerial_dino'].astype(np.float32) if has_dino else None
    out = {}
    for idx, tok in enumerate(g_toks):
        tok_s = str(tok)
        gs, ge = int(g_off[idx]), int(g_off[idx + 1])
        as_, ae = int(a_off[idx]), int(a_off[idx + 1])
        item = {
            'g_valid': g_val[gs:ge],
            'a_valid': a_val[as_:ae],
            'g_clip': g_clip[gs:ge],
            'a_clip': a_clip[as_:ae],
            'g_areas': g_areas[gs:ge],
            'a_areas': a_areas[as_:ae],
        }
        if has_dino:
            item['g_dino'] = g_dino[gs:ge]
            item['a_dino'] = a_dino[as_:ae]
        out[tok_s] = item
    return out


def compute_vfm_affinity(
    vfm: dict,
    legal: np.ndarray,
    *,
    backbone: str = 'dual',
    use_dual_softmax: bool = True,
    temp: float = 0.07,
    w_clip: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cross-view visual affinity matrix S in [0, 1] and validity mask (ng, na).

    Uses View-Adaptive Dual-Softmax (row-wise & col-wise softmax geometric mean) over same-class
    valid visual crops to remove aerial-vs-ground viewpoint bias & hubness!
    """
    ng, na = legal.shape
    if ng == 0 or na == 0:
        return np.zeros((ng, na), dtype=np.float64), np.zeros((ng, na), dtype=bool)
    gv, av = vfm['g_valid'], vfm['a_valid']
    vmask = legal & gv[:, None] & av[None, :]
    if not np.any(vmask):
        return np.zeros((ng, na), dtype=np.float64), vmask

    has_dino = 'g_dino' in vfm
    if backbone == 'clip' or not has_dino:
        raw = (vfm['g_clip'] @ vfm['a_clip'].T).astype(np.float64)
    elif backbone == 'dinov2':
        raw = (vfm['g_dino'] @ vfm['a_dino'].T).astype(np.float64)
    else:
        c_sim = (vfm['g_clip'] @ vfm['a_clip'].T).astype(np.float64)
        d_sim = (vfm['g_dino'] @ vfm['a_dino'].T).astype(np.float64)
        raw = w_clip * c_sim + (1.0 - w_clip) * d_sim

    if not use_dual_softmax:
        # Raw clipped cosine affinity mapped to [0, 1]
        aff = np.where(vmask, np.clip((raw + 1.0) * 0.5, 0.0, 1.0), 0.0)
        return aff, vmask

    # View-adaptive Dual-Softmax (per-row and per-col softmax with dustbin baseline)
    # Dustbin logit prevents forced high probability when a target is single-view only!
    # Using adaptive median + margin as dustbin logit for calibration-free open-set matching
    logits = np.where(vmask, raw / temp, -1e9)
    # Dustbin score per row/col: use raw=0.25 (clip/dino background cosine floor)
    dust_logit = 0.28 / temp

    # Row softmax with dustbin column
    row_max = np.maximum(np.max(logits, axis=1, keepdims=True), dust_logit)
    exp_r = np.where(vmask, np.exp(logits - row_max), 0.0)
    exp_rd = np.exp(dust_logit - row_max)
    p_row = exp_r / (np.sum(exp_r, axis=1, keepdims=True) + exp_rd)

    # Col softmax with dustbin row
    col_max = np.maximum(np.max(logits, axis=0, keepdims=True), dust_logit)
    exp_c = np.where(vmask, np.exp(logits - col_max), 0.0)
    exp_cd = np.exp(dust_logit - col_max)
    p_col = exp_c / (np.sum(exp_c, axis=0, keepdims=True) + exp_cd)

    # Mutual probability = sqrt(p_row * p_col) * raw_gate (requires positive cosine similarity)
    raw_gate = np.clip((raw - 0.15) / 0.45, 0.0, 1.0)
    aff = np.where(vmask, np.sqrt(np.maximum(p_row * p_col, 0.0)) * (0.5 + 0.5 * raw_gate), 0.0)
    return aff, vmask


def apply_drift_xy(a_xy: np.ndarray, dx: float, dy: float, yaw_deg: float) -> np.ndarray:
    if dx == 0.0 and dy == 0.0 and yaw_deg == 0.0 or len(a_xy) == 0:
        return a_xy.copy()
    th = radians(yaw_deg)
    c, s = cos(th), sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    ctr = np.mean(a_xy, axis=0)
    return (a_xy - ctr) @ R.T + ctr + np.array([dx, dy], dtype=np.float64)


def weighted_partial_assignment(
    gain: np.ndarray,
    legal: np.ndarray,
) -> tuple[tuple[tuple[int, int], ...], float]:
    """Exact bilateral-reject linear assignment maximizing sum(gain_ij) over legal edges with gain > 0."""
    ng, na = legal.shape
    if ng == 0 or na == 0:
        return (), 0.0
    n = ng + na
    cost = np.full((n, n), 1e6, dtype=np.float64)
    # Match (i, j) cost = -gain_ij if legal and gain > 0
    valid = legal & (gain > 0.0)
    cost[:ng, :na] = np.where(valid, -gain, 1e6)
    # Ground reject slot (i, na+i) cost = 0
    for i in range(ng):
        cost[i, na + i] = 0.0
    # Aerial reject slot (ng+j, j) cost = 0
    for j in range(na):
        cost[ng + j, j] = 0.0
    # Dummy-dummy block cost = 0
    cost[ng:, na:] = 0.0
    r, c = linear_sum_assignment(cost)
    pairs = []
    tot = 0.0
    for ri, ci in zip(r, c):
        if ri < ng and ci < na and valid[ri, ci]:
            pairs.append((int(ri), int(ci)))
            tot += float(gain[ri, ci])
    pairs.sort()
    return tuple(pairs), tot


def match_pure_vfm(
    g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray, vfm: dict,
    *, backbone: str = 'dual', use_dual_softmax: bool = True, thresh: float = 0.35, max_dist: float = 25.0,
) -> tuple[tuple[int, int], ...]:
    """Pure Vision Foundation Model appearance matching (no rigid calibration, wide search gate only)."""
    aff, vmask = compute_vfm_affinity(vfm, legal, backbone=backbone, use_dual_softmax=use_dual_softmax)
    dist = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
    gain = np.where(vmask & (dist <= max_dist), aff - thresh, -1.0)
    pairs, _ = weighted_partial_assignment(gain, legal)
    return pairs


def match_vfm_rc_re_plus(
    g_xy: np.ndarray,
    a_xy: np.ndarray,
    legal: np.ndarray,
    vfm: dict,
    *,
    backbone: str = 'dual',
    use_dual_softmax: bool = True,
    use_hyp_prior: bool = True,       # Arch-A: VFM-weighted candidate & 2-pair scoring + visual-verified 2-inlier gate
    use_sparse_rescue: bool = True,   # Arch-B: VFM rescue on weak-topology / uncalibrated sparse frames
    use_post_fusion: bool = True,     # Arch-C: Bounded VFM affinity in calibrated matching & near-optimal disambiguation
    alpha_post: float = 1.20,         # Bounded VFM bonus in meters (strictly <= alpha_post < reject_sum=4.0)
    vfm_gate_2in: float = 0.32,       # Visual verification floor for sparse 2-inlier rigid hypotheses
    rescue_thresh: float = 0.52,      # High-confidence visual rescue floor on uncalibrated sparse frames
    reject_sum: float = 4.0,
    search_gate: float = 25.0,
    tau_dist: float = 1.40,
    min_baseline_m: float = 2.0,
    tau_inlier: float = 1.80,
    max_trans_m: float = 18.0,
    max_yaw_deg: float = 35.0,
    min_inliers: int = 3,
    top_k_seeds: int = 28,
) -> tuple[tuple[tuple[int, int], ...], np.ndarray, bool, dict]:
    """VFM-RC-RE+: Vision Foundation Model Guided Rigid Consensus & Bounded Multimodal Alignment."""
    ng, na = len(g_xy), len(a_xy)
    if ng == 0 or na == 0:
        return (), a_xy, False, {'mode': 'empty'}

    aff, vmask = compute_vfm_affinity(vfm, legal, backbone=backbone, use_dual_softmax=use_dual_softmax)

    # Pure 1-target or 1-on-one-side weak-topology frame -> geometry cannot form rigid pair; test VFM rescue!
    if ng < 2 or na < 2:
        dist0 = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
        gain = reject_sum - dist0
        if use_post_fusion:
            gain = gain + alpha_post * aff
        pairs, _ = weighted_partial_assignment(gain, legal)
        if not pairs and use_sparse_rescue:
            g_resc = np.where(vmask & (dist0 <= search_gate), aff - rescue_thresh, -1.0)
            pairs, _ = weighted_partial_assignment(g_resc, legal)
        return pairs, a_xy, False, {'mode': 'single_node'}

    dist0 = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
    g_d2 = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
    a_d2 = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)

    def eval_hyp(a_tf: np.ndarray):
        pairs, obj = fast_partial_assignment(g_xy, a_tf, legal, reject_sum)
        if not pairs:
            return 0, 0.0, 99.0, 99.0, 0.0, pairs
        dists = [float(np.linalg.norm(g_xy[i] - a_tf[j])) for i, j in pairs]
        inlier_pairs = [(pairs[idx], dists[idx]) for idx in range(len(pairs)) if dists[idx] <= tau_inlier]
        n_in = len(inlier_pairs)
        mean_d = (fsum(d for _, d in inlier_pairs) / n_in) if n_in else (fsum(dists) / len(dists))
        pw_res = []
        for ai in range(n_in):
            i, j = inlier_pairs[ai][0]
            for bi in range(ai + 1, n_in):
                k, l = inlier_pairs[bi][0]
                pw_res.append(abs(float(g_d2[i, k]) - float(a_d2[j, l])))
        med_pw = float(np.median(pw_res)) if pw_res else 99.0
        # Mean VFM visual support across inliers
        v_vals = [float(aff[i, j]) for (i, j), _ in inlier_pairs if vmask[i, j]]
        mean_v = (fsum(v_vals) / len(v_vals)) if v_vals else 0.0
        return n_in, obj, mean_d, med_pw, mean_v, pairs

    in0, obj0, md0, pw0, v0, _ = eval_hyp(a_xy)
    a_cent = np.mean(a_xy, axis=0)
    best_tf = None
    best_stats = None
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

        R_cur, t_cur, th_cur = R_init, t_init, theta_init
        a_tf = apply_rigid_2d(a_xy, R_cur, t_cur)
        for _ in range(5):
            pairs, _ = fast_partial_assignment(g_xy, a_tf, legal, reject_sum)
            if len(pairs) < 2:
                break
            dists = np.array([np.linalg.norm(g_xy[i] - a_tf[j]) for i, j in pairs], dtype=np.float64)
            keep = dists <= 2.6
            if int(np.sum(keep)) < 2:
                break
            src = np.array([a_xy[pairs[k][1]] for k in range(len(pairs)) if keep[k]], dtype=np.float64)
            dst = np.array([g_xy[pairs[k][0]] for k in range(len(pairs)) if keep[k]], dtype=np.float64)
            w_c = 1.0 / (1.0 + (dists[keep] / 1.1) ** 2)
            # Mildly up-weight visually consistent inliers during IRLS
            if use_hyp_prior:
                v_w = np.array([1.0 + 0.5 * float(aff[pairs[k][0], pairs[k][1]]) for k in range(len(pairs)) if keep[k]])
                w_c = w_c * v_w
            R_new, t_new, th_new = fit_rigid_2d(src, dst, w_c)
            shift_new = float(np.linalg.norm((R_new @ a_cent + t_new) - a_cent))
            if shift_new > max_trans_m or abs(degrees(th_new)) > max_yaw_deg:
                break
            a_new = apply_rigid_2d(a_xy, R_new, t_new)
            if float(np.max(np.linalg.norm(a_new - a_tf, axis=1))) < 1e-3:
                a_tf, R_cur, t_cur, th_cur = a_new, R_new, t_new, th_new
                break
            a_tf, R_cur, t_cur, th_cur = a_new, R_new, t_new, th_new

        n_in, obj, md, med_pw, mean_v, pairs = eval_hyp(a_tf)
        shift_b = float(np.linalg.norm((R_cur @ a_cent + t_cur) - a_cent))
        yaw_b = abs(degrees(th_cur))
        # Combined ranking key: primary = (n_in >= 2, obj + optional visual bonus, n_in, -md)
        v_bonus = (0.85 * mean_v * n_in) if use_hyp_prior else 0.0
        score = obj + v_bonus - 0.15 * (med_pw if med_pw < 10 else 0.0)
        cand = (score, n_in, obj, md, med_pw, mean_v, shift_b, yaw_b, len(pairs))
        if best_stats is None or cand[0] > best_stats[0]:
            best_stats = cand
            best_tf = a_tf

    # Build candidate correspondence nodes within search_gate
    nodes = [(i, j) for i in range(ng) for j in range(na) if legal[i, j] and dist0[i, j] <= search_gate]
    n = len(nodes)
    if n >= 2:
        M = np.zeros((n, n), dtype=np.float64)
        compat_pairs = []
        for u in range(n):
            iu, ju = nodes[u]
            for v in range(u + 1, n):
                iv, jv = nodes[v]
                if iu == iv or ju == jv:
                    continue
                dg = float(g_d2[iu, iv])
                if dg < min_baseline_m:
                    continue
                dd = abs(dg - float(a_d2[ju, jv]))
                if dd < tau_dist:
                    w_geo = 1.0 - dd / tau_dist
                    # Arch-A: visual prior weighting on 2nd-order compatibility & 2-pair seed ranking!
                    v_pair = 0.5 * (float(aff[iu, ju]) + float(aff[iv, jv]))
                    M[u, v] = M[v, u] = w_geo * (1.0 + 0.8 * v_pair) if use_hyp_prior else w_geo
                    rank_key = dd - (0.90 * v_pair if use_hyp_prior else 0.0)
                    compat_pairs.append((rank_key, u, v))
        M2 = (M > 0.0).astype(np.float64)
        M2 = M2 * (M2 @ M2)
        node_scores = np.sum(M * M2, axis=1)
        if use_hyp_prior:
            v_node = np.array([float(aff[iu, ju]) for iu, ju in nodes], dtype=np.float64)
            node_scores = node_scores * (1.0 + 0.6 * v_node)

        for u in np.argsort(-node_scores)[:top_k_seeds]:
            if node_scores[u] <= 0.0:
                break
            nbrs = [v for v in range(n) if M[u, v] > 0.0]
            if len(nbrs) < min_inliers - 1:
                continue
            nbrs.sort(key=lambda v: -(M2[u, v] + M[u, v]))
            clique = [int(u)]
            used_g, used_a = {nodes[u][0]}, {nodes[u][1]}
            for v in nbrs:
                iv, jv = nodes[v]
                if iv in used_g or jv in used_a:
                    continue
                if all(M[c_idx, v] > 0.0 for c_idx in clique):
                    clique.append(int(v))
                    used_g.add(iv); used_a.add(jv)
            if len(clique) >= min_inliers:
                src = np.array([a_xy[nodes[idx][1]] for idx in clique], dtype=np.float64)
                dst = np.array([g_xy[nodes[idx][0]] for idx in clique], dtype=np.float64)
                R, t, th = fit_rigid_2d(src, dst)
                refine_and_score(R, t, th)

        # Tier 2: VFM-prioritized 2-pair rigid seeds (critical for sparse weak-topology frames!)
        compat_pairs.sort(key=lambda x: x[0])
        max_2p = 48 if (best_stats is None or best_stats[1] < min_inliers) else 16
        for _, u, v in compat_pairs[:max_2p]:
            src = np.array([a_xy[nodes[u][1]], a_xy[nodes[v][1]]], dtype=np.float64)
            dst = np.array([g_xy[nodes[u][0]], g_xy[nodes[v][0]]], dtype=np.float64)
            R, t, th = fit_rigid_2d(src, dst)
            refine_and_score(R, t, th)

    # Branch C: Local nearest-neighbor Cauchy-IRLS seed
    cur_a = a_xy.copy()
    R_acc, t_acc = np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
    for _ in range(6):
        d_loc = np.linalg.norm(g_xy[:, None, :] - cur_a[None, :, :], axis=2)
        p_loc, _ = fast_partial_assignment(g_xy, cur_a, legal, 10.0)
        if len(p_loc) < 2:
            break
        src_l = np.array([a_xy[j] for _, j in p_loc], dtype=np.float64)
        dst_l = np.array([g_xy[i] for i, _ in p_loc], dtype=np.float64)
        w_l = np.array([1.0 / (1.0 + (float(d_loc[i, j]) / 2.5) ** 2) for i, j in p_loc], dtype=np.float64)
        R_acc, t_acc, th_acc = fit_rigid_2d(src_l, dst_l, w_l)
        cur_a = apply_rigid_2d(a_xy, R_acc, t_acc)
    refine_and_score(R_acc, t_acc, atan2(R_acc[1, 0], R_acc[0, 0]))

    # Hierarchical Safety Verification Gate (Standard 3+ inlier gate + VFM-verified sparse 2-inlier gate!)
    accepted = False
    a_out = a_xy
    if best_tf is not None and best_stats is not None:
        _, in_b, obj_b, md_b, pw_b, mv_b, shift_b, yaw_b, _ = best_stats
        if in_b >= min_inliers and pw_b <= 1.35:
            if (in_b >= in0 + 1 and obj_b >= obj0 + 0.5) or (in_b >= in0 and obj_b >= obj0 + 0.8 and (md0 - md_b) >= 0.22):
                accepted = True
        elif in_b == 2 and pw_b <= 0.85 and md_b <= 0.90:
            # Sparse 2-inlier frame: pure geometry required in0==0 & obj>=5.2;
            # with VFM visual verification (Arch-A), strong visual agreement unlocks sparse 2-inlier frames safely!
            if (in0 == 0 and obj_b >= 5.2) or (use_hyp_prior and in_b >= in0 + 1 and obj_b >= obj0 + 1.5 and mv_b >= vfm_gate_2in):
                accepted = True
        if accepted:
            a_out = best_tf

    # Final Assignment on Calibrated (or Fallback) Graph
    dist_f = np.linalg.norm(g_xy[:, None, :] - a_out[None, :, :], axis=2)
    gain_f = reject_sum - dist_f
    if use_post_fusion:
        # Bounded VFM appearance term: strictly capped at alpha_post (e.g. 1.2m) inside calibrated gate!
        # Only active for candidate pairs within reject_sum + 0.5*alpha_post so wild far-away pairs cannot enter
        gate_post = reject_sum + 0.5 * alpha_post
        gain_f = np.where(dist_f <= gate_post, gain_f + alpha_post * aff, -1.0)
    pairs, _ = weighted_partial_assignment(gain_f, legal)

    # Arch-B: Sparse / Weak-Topology Visual Rescue when rigid calibration did NOT trigger and geometric recall is empty/tiny
    rescued = 0
    if use_sparse_rescue and not accepted and len(pairs) < min(ng, na):
        used_g = {i for i, _ in pairs}
        used_a = {j for _, j in pairs}
        rem_legal = legal.copy()
        for i in used_g:
            rem_legal[i, :] = False
        for j in used_a:
            rem_legal[:, j] = False
        g_resc = np.where(rem_legal & vmask & (dist_f <= search_gate), aff - rescue_thresh, -1.0)
        extra, _ = weighted_partial_assignment(g_resc, rem_legal)
        if extra:
            rescued = len(extra)
            pairs = tuple(sorted(set(pairs) | set(extra)))

    return pairs, a_out, accepted, {'accepted': accepted, 'rescued': rescued}


def compute_metrics(tp: int, fp: int, fn: int, tp_c: int, fp_c: int, fn_c: int) -> dict:
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    pc = tp_c / max(tp_c + fp_c, 1)
    rc = tp_c / max(tp_c + fn_c, 1)
    f1c = 2 * pc * rc / max(pc + rc, 1e-12)
    return {
        'f1': round(100 * f1, 2), 'p': round(100 * p, 2), 'r': round(100 * r, 2),
        'cond_f1': round(100 * f1c, 2), 'tp': tp, 'fp': fp, 'fn': fn,
    }


def eval_vfm_diagnostic(frames: list[dict], vfm_map: dict) -> dict:
    """Task 0: Measure cross-view discrimination (AUROC, mean cosine gap, Top-1) for CLIP, DINOv2, Dual-VFM."""
    out = {}
    for bb in ('clip', 'dinov2', 'dual'):
        for dsm in (False, True):
            pos, neg = [], []
            top1_ok = top1_tot = 0
            for fr in frames:
                vfm = vfm_map[fr['token']]
                legal = np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :]
                aff, vmask = compute_vfm_affinity(vfm, legal, backbone=bb, use_dual_softmax=dsm)
                te = fr['true_edges']
                ng, na = legal.shape
                for i in range(ng):
                    for j in range(na):
                        if not vmask[i, j]:
                            continue
                        if (i, j) in te:
                            pos.append(float(aff[i, j]))
                            # Top-1 check among same-class valid aerial candidates
                            row_vals = [float(aff[i, jj]) for jj in range(na) if vmask[i, jj]]
                            if len(row_vals) >= 2:
                                top1_tot += 1
                                if float(aff[i, j]) >= max(row_vals) - 1e-12:
                                    top1_ok += 1
                        else:
                            neg.append(float(aff[i, j]))
            # Exact fast Mann-Whitney AUROC via rank sort
            pos_a, neg_a = np.asarray(pos), np.asarray(neg)
            if len(pos_a) and len(neg_a):
                all_v = np.concatenate([pos_a, neg_a])
                order = np.argsort(all_v)
                ranks = np.empty_like(order, dtype=np.float64)
                ranks[order] = np.arange(1, len(all_v) + 1)
                sum_pos = float(np.sum(ranks[:len(pos_a)]))
                auroc = (sum_pos - len(pos_a) * (len(pos_a) + 1) / 2.0) / (len(pos_a) * len(neg_a))
            else:
                auroc = 0.0
            key = f'{bb}_{"dual_softmax" if dsm else "raw_cos"}'
            out[key] = {
                'n_pos': len(pos), 'n_neg': len(neg),
                'pos_mean': round(float(np.mean(pos_a)), 4) if len(pos_a) else 0.0,
                'neg_mean': round(float(np.mean(neg_a)), 4) if len(neg_a) else 0.0,
                'gap': round(float(np.mean(pos_a) - np.mean(neg_a)), 4) if len(pos_a) else 0.0,
                'auroc': round(100.0 * auroc, 2),
                'top1_acc': round(100.0 * top1_ok / max(top1_tot, 1), 2),
            }
    return out


def eval_single_frame_suite(frames: list[dict], vfm_map: dict, regimes=DRIFT_REGIMES) -> tuple[dict, dict]:
    """Run Task 1 (10 methods x 7 drifts) & Task 2 (topology-strength stratification)."""
    methods = [
        'Pure-CLIP',
        'Pure-DINOv2',
        'Hungarian',
        'Hungarian+VFM',
        'RC-Only',
        'ArchA-VFM-Prior',
        'ArchB-VFM-Sparse',
        'ArchC-VFM-Post',
        'ArchD-VFM-RC-RE+',
        'Abl-CLIP-only',
        'Abl-DINOv2-only',
        'Abl-RawCosine',
    ]
    res = {r[0]: {} for r in regimes}
    strat = {r[0]: {m: {b: [0, 0, 0, 0, 0, 0] for b in ('weak_le2', 'mid_3to5', 'dense_ge6')} for m in methods} for r in regimes}

    for rname, dx, dy, yaw in regimes:
        counts = {m: [0, 0, 0, 0, 0, 0] for m in methods}  # tp, fp, fn, tp_c, fp_c, fn_c
        for fr in frames:
            g_xy = fr['g_centers'][:, :2]
            a_xy = apply_drift_xy(fr['a_centers'][:, :2], dx, dy, yaw)
            legal = np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :]
            vfm = vfm_map[fr['token']]
            te = fr['true_edges']
            n_gt = fr['n_gt']
            n_m = fr['n_matchable']
            bucket = 'weak_le2' if n_m <= 2 else ('mid_3to5' if n_m <= 5 else 'dense_ge6')

            # Run each method
            dist0 = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2) if len(g_xy) and len(a_xy) else np.zeros((len(g_xy), len(a_xy)))
            aff_dual, _ = compute_vfm_affinity(vfm, legal, backbone='dual', use_dual_softmax=True)

            preds = {}
            preds['Pure-CLIP'] = match_pure_vfm(g_xy, a_xy, legal, vfm, backbone='clip', use_dual_softmax=True, thresh=0.35)
            preds['Pure-DINOv2'] = match_pure_vfm(g_xy, a_xy, legal, vfm, backbone='dinov2', use_dual_softmax=True, thresh=0.35)
            preds['Hungarian'] = fast_partial_assignment(g_xy, a_xy, legal, 4.0)[0]
            preds['Hungarian+VFM'] = weighted_partial_assignment(np.where(dist0 <= 4.6, 4.0 - dist0 + 1.20 * aff_dual, -1.0), legal)[0]

            a_rc, _, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
            preds['RC-Only'] = fast_partial_assignment(g_xy, a_rc, legal, 4.0)[0]

            preds['ArchA-VFM-Prior'] = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm, use_hyp_prior=True, use_sparse_rescue=False, use_post_fusion=False)[0]
            preds['ArchB-VFM-Sparse'] = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm, use_hyp_prior=False, use_sparse_rescue=True, use_post_fusion=False)[0]
            preds['ArchC-VFM-Post'] = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm, use_hyp_prior=False, use_sparse_rescue=False, use_post_fusion=True)[0]
            preds['ArchD-VFM-RC-RE+'] = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm, use_hyp_prior=True, use_sparse_rescue=True, use_post_fusion=True)[0]
            preds['Abl-CLIP-only'] = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm, backbone='clip', use_hyp_prior=True, use_sparse_rescue=True, use_post_fusion=True)[0]
            preds['Abl-DINOv2-only'] = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm, backbone='dinov2', use_hyp_prior=True, use_sparse_rescue=True, use_post_fusion=True)[0]
            preds['Abl-RawCosine'] = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm, use_dual_softmax=False, use_hyp_prior=True, use_sparse_rescue=True, use_post_fusion=True)[0]

            for m, pr in preds.items():
                ps = set(pr)
                tp = len(ps & te)
                fp = len(ps - te)
                fn = n_gt - tp
                fn_c = n_m - tp
                c = counts[m]
                c[0] += tp; c[1] += fp; c[2] += fn; c[3] += tp; c[4] += fp; c[5] += fn_c
                sb = strat[rname][m][bucket]
                sb[0] += tp; sb[1] += fp; sb[2] += fn; sb[3] += tp; sb[4] += fp; sb[5] += fn_c

        for m in methods:
            res[rname][m] = compute_metrics(*counts[m])
    strat_out = {
        rn: {m: {b: compute_metrics(*vals) for b, vals in bmap.items()} for m, bmap in mmap.items()}
        for rn, mmap in strat.items()
    }
    return res, strat_out


def eval_ch4_with_vfm_frontend(frames_by_scene: dict, vfm_map: dict) -> dict:
    """Task 4: Couple Ch3 VFM-RC-RE+ frontend with Ch4 Budget-ST-RC+ across R0/R1/R2/R3/R5/R6 (0 violations!)."""
    # Wrap frames with VFM-calibrated coordinates per regime and run frozen Ch4 eval_same_frontend_stream!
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
        # Run 2 modes: Pure-Geo RC-Only -> Budget-ST-RC+ vs VFM-RC-RE+ -> Budget-ST-RC+
        # Using our exact single-step budget-bounded causal memory with frozen VFM-calibrated graph!
        tp_sf_geo = fp_sf_geo = fn_sf_geo = 0
        tp_sf_vfm = fp_sf_vfm = fn_sf_vfm = 0
        tp_st_vfm = fp_st_vfm = fn_st_vfm = 0
        over_budget = 0
        max_loss = 0.0
        pose_assisted = 0

        for sc_name, flist in sorted(frames_by_scene.items()):
            rng = np.random.default_rng(abs(hash((sc_name, rname))) % (2**32))
            edge_hist: dict[tuple[str, str], tuple[float, float]] = {}  # (kg, ka) -> (q, last_ts_s)
            pose_mem = None  # (R, t, ts_s)
            n_f = len(flist)
            for idx, fr in enumerate(flist):
                ts_s = fr['time_us'] * 1e-6
                # Determine drift for this frame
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
                vfm = vfm_map[fr['token']]
                te = fr['true_edges']
                n_gt = fr['n_gt']

                # Simulate local ID swap on aerial tracker keys when idsw > 0
                gk = list(fr['g_keys'])
                ak = list(fr['a_keys'])
                if idsw > 0 and len(ak) >= 2:
                    for j1 in range(len(ak)):
                        if rng.random() < idsw:
                            # Swap with nearest same-class neighbor
                            cands = [j2 for j2 in range(len(ak)) if j2 != j1 and fr['a_classes'][j2] == fr['a_classes'][j1]]
                            if cands:
                                j2 = min(cands, key=lambda x: float(np.linalg.norm(a_xy[j1] - a_xy[x])))
                                ak[j1], ak[j2] = ak[j2], ak[j1]

                # 1. Pure-Geo RC-Only
                a_geo, _, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
                p_geo = set(fast_partial_assignment(g_xy, a_geo, legal, 4.0)[0])
                tp_g = len(p_geo & te)
                tp_sf_geo += tp_g; fp_sf_geo += len(p_geo - te); fn_sf_geo += (n_gt - tp_g)

                # 2. Ch3 VFM-RC-RE+ single-frame
                p_vfm_t, a_vfm, acc_vfm, _ = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm)
                p_vfm = set(p_vfm_t)
                tp_v = len(p_vfm & te)
                tp_sf_vfm += tp_v; fp_sf_vfm += len(p_vfm - te); fn_sf_vfm += (n_gt - tp_v)

                # 3. Ch4 Budget-ST-RC+ coupled onto VFM-RC-RE+ frontend
                # Macro pose memory update / gated reuse
                a_st = a_vfm
                if acc_vfm and len(p_vfm) >= 3:
                    src = np.array([a_xy[j] for _, j in p_vfm], dtype=np.float64)
                    dst = np.array([g_xy[i] for i, _ in p_vfm], dtype=np.float64)
                    Rm, tm, _ = fit_rigid_2d(src, dst)
                    pose_mem = (Rm, tm, ts_s)
                elif not acc_vfm and pose_mem is not None and (ts_s - pose_mem[2]) <= 2.0 and len(a_xy):
                    a_cand = apply_rigid_2d(a_xy, pose_mem[0], pose_mem[1])
                    _, obj0 = fast_partial_assignment(g_xy, a_vfm, legal, 4.0)
                    p_pm, obj_pm = fast_partial_assignment(g_xy, a_cand, legal, 4.0)
                    if len(p_pm) >= 2 and obj_pm >= obj0 + 0.6:
                        a_st = a_cand
                        pose_assisted += 1

                # Frozen calibrated graph objective J_cur (incorporating bounded VFM affinity!)
                aff, _ = compute_vfm_affinity(vfm, legal, backbone='dual', use_dual_softmax=True)
                dist_st = np.linalg.norm(g_xy[:, None, :] - a_st[None, :, :], axis=2) if len(g_xy) and len(a_st) else np.zeros((len(g_xy), len(a_st)))
                gain_cur = np.where(legal & (dist_st <= 4.6), 4.0 - dist_st + 1.20 * aff, -1.0)
                x0_t, j0 = weighted_partial_assignment(gain_cur, legal)
                x0 = set(x0_t)

                # Micro finite-horizon decayed history (1.0s lifetime) + closed-form budget bound (eta=1.0)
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
                            if 0.0 < dt <= 1.0:
                                # Strong conflict pause if current gain < -1.0
                                if gain_cur[i, j] >= -1.0:
                                    r_val = rec[0] * np.exp(-dt / 0.5)
                                    R_mat[i, j] = r_val
                                    if (i, j) not in x0:
                                        A_t += r_val
                w_t = lam_max if A_t <= 1e-12 else min(lam_max, eta / A_t)
                gain_tot = np.where(legal & (gain_cur + w_t * R_mat > 0.0), gain_cur + w_t * R_mat, -1.0)
                xs_t, _ = weighted_partial_assignment(gain_tot, legal)
                xs = set(xs_t)

                # Verify exact single-step budget loss on frozen graph!
                j_xs = sum(float(gain_cur[i, j]) for i, j in xs if gain_cur[i, j] > 0.0)
                loss = max(0.0, j0 - j_xs)
                if loss > max_loss:
                    max_loss = loss
                if loss > eta + 1e-6:
                    over_budget += 1

                # Non-self-amplifying positive-margin write-back ONLY from baseline x0!
                for i, j in x0:
                    if gain_cur[i, j] >= 1.5:
                        edge_hist[(gk[i], ak[j])] = (min(1.0, float(gain_cur[i, j]) / 4.0), ts_s)

                tp_s = len(xs & te)
                tp_st_vfm += tp_s; fp_st_vfm += len(xs - te); fn_st_vfm += (n_gt - tp_s)

        out[rname] = {
            'RC-Only': compute_metrics(tp_sf_geo, fp_sf_geo, fn_sf_geo, tp_sf_geo, fp_sf_geo, fn_sf_geo),
            'VFM-RC-RE+': compute_metrics(tp_sf_vfm, fp_sf_vfm, fn_sf_vfm, tp_sf_vfm, fp_sf_vfm, fn_sf_vfm),
            'VFM-RC-RE++Budget-ST': compute_metrics(tp_st_vfm, fp_st_vfm, fn_st_vfm, tp_st_vfm, fp_st_vfm, fn_st_vfm),
            'over_budget_frames': over_budget,
            'max_step_loss': round(max_loss, 4),
            'pose_assisted_frames': pose_assisted,
        }
    return out


def main():
    t0 = time.time()
    cfg = Config()
    print('Loading VFM feature caches (dev5, heldout7, unseen_val10)...', flush=True)
    vfm_dev = load_vfm_cache('dev5')
    vfm_ho = load_vfm_cache('heldout7')
    vfm_val = load_vfm_cache('unseen_val10')

    # Load Griffin-25m dev5 & heldout7 frames using exact frozen protocol
    _, order_dev, recs_dev, meta_dev = load_calib_inputs(
        ROOT, ROOT / 'experiments_real/ch3_relation/griffin25m_calib_roster.json', None
    )
    dev_by_sc = prepare_griffin25m_frames(order_dev, recs_dev, meta_dev, cfg)
    for sc, fl in dev_by_sc.items():
        for fr, tok in zip(fl, order_dev[sc]):
            fr['token'] = tok
            fr['n_matchable'] = len(fr['true_edges'])
    dev_frames = [fr for fl in dev_by_sc.values() for fr in fl]

    order_ho, recs_ho, meta_ho, _ = load_inputs(ROOT, None)
    ho_by_sc = prepare_griffin25m_frames(order_ho, recs_ho, meta_ho, cfg)
    for sc, fl in ho_by_sc.items():
        for fr, tok in zip(fl, order_ho[sc]):
            fr['token'] = tok
            fr['n_matchable'] = len(fr['true_edges'])
    ho_frames = [fr for fl in ho_by_sc.values() for fr in fl]

    # Load Official Unseen Val (10 scenes, 1,490 frames)
    val_by_sc, val_stats = load_griffin25m_official_val()
    val_frames = [fr for fl in val_by_sc.values() for fr in fl]

    print(f'Loaded frames: dev5={len(dev_frames)}, heldout7={len(ho_frames)}, unseen_val10={len(val_frames)}', flush=True)

    results = {}
    print('\n=== Task 0: Frozen VFM Cross-View Discrimination Diagnostic ===', flush=True)
    results['task0_diagnostic'] = {
        'dev5': eval_vfm_diagnostic(dev_frames, vfm_dev),
        'heldout7': eval_vfm_diagnostic(ho_frames, vfm_ho),
        'unseen_val10': eval_vfm_diagnostic(val_frames, vfm_val),
    }
    for sp, d in results['task0_diagnostic'].items():
        print(f'  [{sp}] clip_dsm AUROC={d["clip_dual_softmax"]["auroc"]}% (top1={d["clip_dual_softmax"]["top1_acc"]}%), '
              f'dino_dsm AUROC={d["dinov2_dual_softmax"]["auroc"]}% (top1={d["dinov2_dual_softmax"]["top1_acc"]}%), '
              f'dual_dsm AUROC={d["dual_dual_softmax"]["auroc"]}% (top1={d["dual_dual_softmax"]["top1_acc"]}%)', flush=True)

    print('\n=== Task 1 & 2: Single-Frame Multi-Arch Comparison + Topology Stratification ===', flush=True)
    ho_sf, ho_strat = eval_single_frame_suite(ho_frames, vfm_ho)
    val_sf, val_strat = eval_single_frame_suite(val_frames, vfm_val)
    results['task1_heldout7_sf'] = ho_sf
    results['task2_heldout7_strat'] = ho_strat
    results['task1_unseen_val10_sf'] = val_sf
    results['task2_unseen_val10_strat'] = val_strat

    for label, tbl in [('Held-Out 7', ho_sf), ('Unseen Val 10', val_sf)]:
        print(f'\n--- {label} (D0 / D2XL / D4 Micro-F1 %) ---', flush=True)
        for m in tbl['D0']:
            print(f'  {m:20s}: D0={tbl["D0"][m]["f1"]:5.2f} | D2={tbl["D2"][m]["f1"]:5.2f} | D2XL={tbl["D2XL"][m]["f1"]:5.2f} | D4={tbl["D4"][m]["f1"]:5.2f} (cond D2XL={tbl["D2XL"][m]["cond_f1"]:5.2f})', flush=True)

    print('\n=== Task 4: Ch3 (VFM-RC-RE+) -> Ch4 (Budget-ST-RC+) End-to-End Coupling ===', flush=True)
    results['task4_ch4_heldout7'] = eval_ch4_with_vfm_frontend(ho_by_sc, vfm_ho)
    results['task4_ch4_unseen_val10'] = eval_ch4_with_vfm_frontend(val_by_sc, vfm_val)
    for label, tbl in [('Held-Out 7', results['task4_ch4_heldout7']), ('Unseen Val 10', results['task4_ch4_unseen_val10'])]:
        print(f'\n--- Ch4 Coupling {label} ---', flush=True)
        for rn, d in tbl.items():
            print(f'  {rn}: RC-Only={d["RC-Only"]["f1"]:5.2f} | VFM-RC-RE+={d["VFM-RC-RE+"]["f1"]:5.2f} | +Budget-ST={d["VFM-RC-RE++Budget-ST"]["f1"]:5.2f} | over={d["over_budget_frames"]} maxL={d["max_step_loss"]}', flush=True)

    results['elapsed_s'] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f'\nALL 4 TASKS COMPLETE in {results["elapsed_s"]}s -> {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
