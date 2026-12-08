#!/usr/bin/env python3
"""Real-World Outdoor AG-VPReID (CVPR 2025) Cross-View VFM & Open-Set Partial Matching Benchmark.

Uses ALL 1,459 official test pedestrians from AG-VPReID:
  - case1_aerial_to_ground/query/query.zip     (1,459 aerial UAV pedestrian IDs)
  - case1_aerial_to_ground/gallery/gallery.zip (1,459 matching ground camera pedestrian IDs)
  - case2_ground_to_aerial/gallery/gallery (1).zip (1,459 disjoint real outdoor aerial distractor IDs)
Total: 4,377 real-world outdoor RGB crops streamed directly from ZIPs (zero full-dataset unzip!).

Evaluates strictly frozen OpenCLIP ViT-B/32 + DINOv2 ViT-S/14 (identical backbones to Griffin-25m/40m):
  - Task 1: Full 1,459x1,459 cross-view AUROC, A->G & G->A Rank-1 / Rank-5 / mAP (+2,918 distractor gallery)
  - Task 2: Strict ID-disjoint (259 calib / 1,200 unseen test PIDs) Open-Set Multi-Target Partial
            Bipartite Matching over 500 unseen scenes across unilateral aerial clutter ratios 1x..4x.
"""
from __future__ import annotations

from collections import defaultdict
import io
import json
import os
from pathlib import Path
import re
import time
import zipfile

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

ROOT = Path('/root/rjy')
AG_ARCH = ROOT / 'datasets/raw/agvpreid25_archive'
CLIP_CKPT = ROOT / 'models/pretrained/openclip/ViT-B-32.pt'
FEAT_NPZ = ROOT / 'vfm_exp/features/agvpreid_official1459_vfm.npz'
OUT_JSON = ROOT / 'vfm_exp/agvpreid_vfm_results.json'


def pick_one_middle_img_per_pid(zpath: Path, allowed_pids: set[str] | None = None,
                                exclude_pids: set[str] | None = None,
                                max_pids: int | None = None, seed: int = 2026) -> dict[str, str]:
    """Select one deterministic middle frame of the first sorted tracklet per PID."""
    by_pid_tk = defaultdict(lambda: defaultdict(list))
    with zipfile.ZipFile(zpath, 'r') as zf:
        for name in zf.namelist():
            if not name.lower().endswith(('.jpg', '.png')):
                continue
            parts = name.split('/')
            if len(parts) < 3:
                continue
            pid, tk = parts[-3], parts[-2]
            if allowed_pids is not None and pid not in allowed_pids:
                continue
            if exclude_pids is not None and pid in exclude_pids:
                continue
            by_pid_tk[pid][tk].append(name)

    pids = sorted(by_pid_tk.keys())
    if max_pids is not None and len(pids) > max_pids:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(pids), size=max_pids, replace=False).tolist())
        pids = [pids[i] for i in idx]

    selected = {}
    for pid in pids:
        tks = sorted(by_pid_tk[pid].keys())
        imgs = sorted(by_pid_tk[pid][tks[0]])
        selected[pid] = imgs[len(imgs) // 2]
    return selected


def load_crops_from_zip(zpath: Path, pid_to_member: dict[str, str], ordered_pids: list[str]) -> list[np.ndarray]:
    crops = []
    with zipfile.ZipFile(zpath, 'r') as zf:
        for pid in ordered_pids:
            raw = zf.read(pid_to_member[pid])
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert('RGB').resize((224, 224), Image.BILINEAR)
                crops.append(np.asarray(im, dtype=np.uint8))
    return crops


def extract_vfm_features(crops: list[np.ndarray], batch_size: int = 128, threads: int = 16):
    import torch
    import open_clip
    import timm

    torch.set_num_threads(threads)
    n = len(crops)

    jit_m = torch.jit.load(str(CLIP_CKPT), map_location='cpu')
    sd = {k: v.float() for k, v in jit_m.state_dict().items()}
    clip_m = open_clip.create_model('ViT-B-32', pretrained=None, quick_gelu=True)
    clip_m.load_state_dict(sd, strict=False)
    clip_m.eval()
    c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    clip_out = np.zeros((n, 512), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            batch_np = np.stack(crops[i:i + batch_size], axis=0)
            x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - c_mean) / c_std
            feat = clip_m.encode_image(x)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            clip_out[i:i + len(batch_np)] = feat.numpy()
    del clip_m, jit_m, sd

    dino_m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224)
    dino_m.eval()
    d_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    d_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    dino_out = np.zeros((n, 384), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            batch_np = np.stack(crops[i:i + batch_size], axis=0)
            x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - d_mean) / d_std
            feat = dino_m(x)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            dino_out[i:i + len(batch_np)] = feat.numpy()
    del dino_m

    return clip_out, dino_out


def get_or_extract_features():
    if FEAT_NPZ.exists():
        print(f'[cache] Loading {FEAT_NPZ}', flush=True)
        z = np.load(FEAT_NPZ, allow_pickle=False)
        return {k: z[k] for k in z.files}

    t0 = time.time()
    q_zip = AG_ARCH / 'case1_aerial_to_ground/query/query.zip'
    g_zip = AG_ARCH / 'case1_aerial_to_ground/gallery/gallery.zip'
    d_zip = AG_ARCH / 'case2_ground_to_aerial/gallery/gallery (1).zip'

    print('[AG-VPReID] Scanning official test ZIPs...', flush=True)
    a_sel = pick_one_middle_img_per_pid(q_zip)
    g_sel = pick_one_middle_img_per_pid(g_zip, allowed_pids=set(a_sel.keys()))
    common_pids = sorted(set(a_sel.keys()) & set(g_sel.keys()))
    d_sel = pick_one_middle_img_per_pid(d_zip, exclude_pids=set(common_pids), max_pids=len(common_pids), seed=2026)
    dist_pids = sorted(d_sel.keys())
    print(f'[AG-VPReID] Matched PIDs={len(common_pids)}, Aerial Distractor PIDs={len(dist_pids)} '
          f'({time.time()-t0:.1f}s)', flush=True)

    # Extract altitude tags if present in aerial filenames (e.g. A0, A1, A2, A3)
    alt_tags = []
    for pid in common_pids:
        m = re.search(r'A(\d+)', Path(a_sel[pid]).name)
        alt_tags.append(int(m.group(1)) if m else -1)

    t1 = time.time()
    a_crops = load_crops_from_zip(q_zip, a_sel, common_pids)
    g_crops = load_crops_from_zip(g_zip, g_sel, common_pids)
    d_crops = load_crops_from_zip(d_zip, d_sel, dist_pids)
    all_crops = a_crops + g_crops + d_crops
    print(f'[AG-VPReID] Decoded {len(all_crops)} real outdoor RGB crops in {time.time()-t1:.1f}s', flush=True)

    t2 = time.time()
    clip_all, dino_all = extract_vfm_features(all_crops, batch_size=128, threads=16)
    n = len(common_pids)
    nd = len(dist_pids)
    print(f'[AG-VPReID] VFM extraction done in {time.time()-t2:.1f}s', flush=True)

    data = {
        'pids': np.asarray(common_pids),
        'dist_pids': np.asarray(dist_pids),
        'alt_tags': np.asarray(alt_tags, dtype=np.int32),
        'a_clip': clip_all[:n].astype(np.float16),
        'a_dino': dino_all[:n].astype(np.float16),
        'g_clip': clip_all[n:2*n].astype(np.float16),
        'g_dino': dino_all[n:2*n].astype(np.float16),
        'd_clip': clip_all[2*n:2*n+nd].astype(np.float16),
        'd_dino': dino_all[2*n:2*n+nd].astype(np.float16),
    }
    FEAT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEAT_NPZ, **data)
    print(f'[AG-VPReID] Saved {FEAT_NPZ} ({FEAT_NPZ.stat().st_size/1e6:.2f} MB)', flush=True)
    return data


def dual_softmax(sim: np.ndarray, tau: float = 0.07) -> np.ndarray:
    """View-Adaptive Dual-Softmax (row-wise x col-wise temperature-scaled softmax)."""
    s = sim / tau
    sr = s - s.max(axis=1, keepdims=True)
    er = np.exp(sr)
    pr = er / np.maximum(er.sum(axis=1, keepdims=True), 1e-12)
    sc = s - s.max(axis=0, keepdims=True)
    ec = np.exp(sc)
    pc = ec / np.maximum(ec.sum(axis=0, keepdims=True), 1e-12)
    return np.sqrt(np.maximum(pr * pc, 0.0))


def compute_auroc_fast(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact AUROC via rank statistics (handles millions of pairs in <0.1s)."""
    all_v = np.concatenate([pos, neg])
    n_pos = len(pos)
    n_neg = len(neg)
    order = np.argsort(all_v, kind='mergesort')
    ranks = np.empty(len(all_v), dtype=np.float64)
    ranks[order] = np.arange(1, len(all_v) + 1, dtype=np.float64)
    # tie handling on exact equal values
    pos_rank_sum = ranks[:n_pos].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def eval_retrieval_matrix(S: np.ndarray) -> dict:
    """Evaluate 1-to-1 cross-view retrieval on N x M matrix where ground truth is diagonal i==i (0..N-1)."""
    n = S.shape[0]
    pos = np.diag(S[:n, :n])
    mask = np.ones(S.shape, dtype=bool)
    mask[np.arange(n), np.arange(n)] = False
    neg = S[mask]
    auroc = compute_auroc_fast(pos, neg)

    # Row -> Col (e.g. G -> A)
    ranks_r = (S > pos[:, None]).sum(axis=1) + 1  # 1-indexed rank (conservative on ties)
    r1_g2a = float(np.mean(ranks_r == 1))
    r5_g2a = float(np.mean(ranks_r <= 5))
    r10_g2a = float(np.mean(ranks_r <= 10))
    mrr_g2a = float(np.mean(1.0 / ranks_r))

    # Col -> Row (A -> G, restricted to matched cols 0..n-1)
    S_sq = S[:n, :n]
    ranks_c = (S_sq > pos[None, :]).sum(axis=0) + 1
    r1_a2g = float(np.mean(ranks_c == 1))
    r5_a2g = float(np.mean(ranks_c <= 5))
    r10_a2g = float(np.mean(ranks_c <= 10))
    mrr_a2g = float(np.mean(1.0 / ranks_c))

    return {
        'auroc': round(100.0 * auroc, 2),
        'g2a_r1': round(100.0 * r1_g2a, 2),
        'g2a_r5': round(100.0 * r5_g2a, 2),
        'g2a_r10': round(100.0 * r10_g2a, 2),
        'g2a_mAP': round(100.0 * mrr_g2a, 2),
        'a2g_r1': round(100.0 * r1_a2g, 2),
        'a2g_r5': round(100.0 * r5_a2g, 2),
        'a2g_r10': round(100.0 * r10_a2g, 2),
        'a2g_mAP': round(100.0 * mrr_a2g, 2),
    }


def partial_match_bilateral(aff: np.ndarray, tau_rej: float) -> list[tuple[int, int]]:
    """Exact bilateral-reject Hungarian partial matching maximizing sum(aff_ij - tau_rej)."""
    ng, na = aff.shape
    # Equivalent cost minimization: assign (i,j) with cost (tau_rej - aff_ij) only if aff_ij > tau_rej
    # Using augmented (ng+na)x(ng+na) or simply pad reject columns/rows with cost 0!
    M = np.zeros((ng + na, ng + na), dtype=np.float64)
    # top-left (ng x na): match cost = tau_rej - aff
    M[:ng, :na] = tau_rej - aff
    # top-right (ng x ng): reject ground i at cost 0 (only diagonal allowed, off-diag +1e6)
    M[:ng, na:] = 1e6
    np.fill_diagonal(M[:ng, na:], 0.0)
    # bottom-left (na x na): reject aerial j at cost 0
    M[ng:, :na] = 1e6
    np.fill_diagonal(M[ng:, :na], 0.0)
    # bottom-right: dummy 0
    r_ind, c_ind = linear_sum_assignment(M)
    pairs = []
    for r, c in zip(r_ind, c_ind):
        if r < ng and c < na and aff[r, c] > tau_rej:
            pairs.append((int(r), int(c)))
    return pairs


def build_scenes(n_scenes: int, pid_pool: np.ndarray, dist_pool: np.ndarray,
                 k_shared: int, g_unilat: int, a_unilat: int, seed: int):
    rng = np.random.default_rng(seed)
    scenes = []
    for _ in range(n_scenes):
        # sample k_shared + g_unilat unique matched PIDs for ground side
        chosen = rng.choice(pid_pool, size=k_shared + g_unilat, replace=False)
        shared = chosen[:k_shared]
        g_only = chosen[k_shared:]
        # aerial distractors from disjoint distractor pool
        a_only = rng.choice(dist_pool, size=a_unilat, replace=False)
        # ground indices: shared + g_only; aerial indices: shared + a_only (in distractor pool marked negative)
        g_ids = list(shared) + list(g_only)
        # Shuffle order on both sides so there is no diagonal ordering bias
        g_perm = rng.permutation(len(g_ids))
        a_entries = [('m', int(x)) for x in shared] + [('d', int(x)) for x in a_only]
        a_perm = rng.permutation(len(a_entries))
        g_shuf = [int(g_ids[i]) for i in g_perm]
        a_shuf = [a_entries[j] for j in a_perm]
        gt_edges = set()
        for gi, gpid in enumerate(g_shuf):
            for aj, (kind, apid) in enumerate(a_shuf):
                if kind == 'm' and apid == gpid:
                    gt_edges.add((gi, aj))
        scenes.append((g_shuf, a_shuf, gt_edges))
    return scenes


def compute_scene_affinity(method: str, gc: np.ndarray, gd: np.ndarray, ac: np.ndarray, ad: np.ndarray) -> np.ndarray:
    sc = gc @ ac.T
    sd = gd @ ad.T
    if method == 'clip_raw':
        return sc
    elif method == 'clip_ds':
        return dual_softmax(sc, tau=0.07)
    elif method == 'dino_raw':
        return sd
    elif method == 'dino_ds':
        return dual_softmax(sd, tau=0.07)
    elif method == 'dual_raw':
        return 0.5 * sc + 0.5 * sd
    elif method == 'dual_ds':
        return 0.5 * dual_softmax(sc, tau=0.07) + 0.5 * dual_softmax(sd, tau=0.07)
    raise ValueError(method)


def eval_scenes(scenes, method: str, tau_rej: float, g_clip, g_dino, a_clip, a_dino, d_clip, d_dino) -> dict:
    tp = fp = fn = 0
    for g_shuf, a_shuf, gt_edges in scenes:
        gc = g_clip[g_shuf]
        gd = g_dino[g_shuf]
        ac = np.stack([a_clip[idx] if kind == 'm' else d_clip[idx] for kind, idx in a_shuf], axis=0)
        ad = np.stack([a_dino[idx] if kind == 'm' else d_dino[idx] for kind, idx in a_shuf], axis=0)
        aff = compute_scene_affinity(method, gc, gd, ac, ad)
        pred = set(partial_match_bilateral(aff, tau_rej))
        tp += len(pred & gt_edges)
        fp += len(pred - gt_edges)
        fn += len(gt_edges - pred)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return {
        'f1': round(100.0 * f1, 2),
        'prec': round(100.0 * prec, 2),
        'rec': round(100.0 * rec, 2),
        'tp': tp, 'fp': fp, 'fn': fn,
    }


def main():
    t0 = time.time()
    data = get_or_extract_features()
    g_clip = data['g_clip'].astype(np.float32)
    g_dino = data['g_dino'].astype(np.float32)
    a_clip = data['a_clip'].astype(np.float32)
    a_dino = data['a_dino'].astype(np.float32)
    d_clip = data['d_clip'].astype(np.float32)
    d_dino = data['d_dino'].astype(np.float32)
    n = len(g_clip)
    nd = len(d_clip)

    print(f'\n=== TASK 1: Full {n}x{n} Real-World Cross-View Retrieval ===', flush=True)
    # 1a: 1,459 x 1,459 matched matrix
    sc_sq = g_clip @ a_clip.T
    sd_sq = g_dino @ a_dino.T
    mats_sq = {
        'clip_raw': sc_sq,
        'clip_ds': dual_softmax(sc_sq, tau=0.07),
        'dino_raw': sd_sq,
        'dino_ds': dual_softmax(sd_sq, tau=0.07),
        'dual_raw': 0.5 * sc_sq + 0.5 * sd_sq,
        'dual_ds': 0.5 * dual_softmax(sc_sq, tau=0.07) + 0.5 * dual_softmax(sd_sq, tau=0.07),
    }
    res_sq = {}
    for name, M in mats_sq.items():
        r = eval_retrieval_matrix(M)
        res_sq[name] = r
        print(f"  {name:10s} | AUROC={r['auroc']:5.2f}% | A->G R1={r['a2g_r1']:5.2f}% R5={r['a2g_r5']:5.2f}% mAP={r['a2g_mAP']:5.2f}% | "
              f"G->A R1={r['g2a_r1']:5.2f}% R5={r['g2a_r5']:5.2f}% mAP={r['g2a_mAP']:5.2f}%", flush=True)

    # 1b: 1,459 x 2,918 Ground-to-Aerial with 1,459 Real Aerial Distractors
    print(f'\n=== TASK 1B: {n}x{n+nd} Ground-to-Aerial with {nd} Real Aerial Distractors ===', flush=True)
    ac_ext = np.concatenate([a_clip, d_clip], axis=0)
    ad_ext = np.concatenate([a_dino, d_dino], axis=0)
    sc_ext = g_clip @ ac_ext.T
    sd_ext = g_dino @ ad_ext.T
    mats_ext = {
        'clip_raw': sc_ext,
        'clip_ds': dual_softmax(sc_ext, tau=0.07),
        'dino_raw': sd_ext,
        'dino_ds': dual_softmax(sd_ext, tau=0.07),
        'dual_raw': 0.5 * sc_ext + 0.5 * sd_ext,
        'dual_ds': 0.5 * dual_softmax(sc_ext, tau=0.07) + 0.5 * dual_softmax(sd_ext, tau=0.07),
    }
    res_ext = {}
    for name, M in mats_ext.items():
        r = eval_retrieval_matrix(M)
        res_ext[name] = r
        print(f"  {name:10s} | AUROC={r['auroc']:5.2f}% | G->A(+dist) R1={r['g2a_r1']:5.2f}% R5={r['g2a_r5']:5.2f}% mAP={r['g2a_mAP']:5.2f}%", flush=True)

    # Task 2: Strict ID-Disjoint Open-Set Multi-Target Partial Bipartite Matching
    # Shuffle PID indices deterministically once to avoid any ordering bias between calib (259) & test (1,200)
    rng_split = np.random.default_rng(42)
    perm_m = rng_split.permutation(n)
    perm_d = rng_split.permutation(nd)
    calib_m, test_m = perm_m[:259], perm_m[259:]
    calib_d, test_d = perm_d[:259], perm_d[259:]

    methods = ['clip_raw', 'clip_ds', 'dino_raw', 'dino_ds', 'dual_raw', 'dual_ds']
    clutter_cfgs = [
        ('1x_balanced', 6, 2, 2),   # n_G=8, n_A=8  (1.0x)
        ('2x_aerial',   6, 2, 10),  # n_G=8, n_A=16 (2.0x)
        ('3x_aerial',   6, 2, 18),  # n_G=8, n_A=24 (3.0x)
        ('4x_aerial',   6, 2, 26),  # n_G=8, n_A=32 (4.0x, matching Griffin-40m 3.76x aerial clutter!)
    ]

    print('\n=== TASK 2: Open-Set Multi-Target Partial Matching (500 Unseen Scenes, 1,200 Unseen PIDs) ===', flush=True)
    res_openset = {}
    for cname, k_sh, g_un, a_un in clutter_cfgs:
        calib_scenes = build_scenes(150, calib_m, calib_d, k_sh, g_un, a_un, seed=1001)
        test_scenes = build_scenes(500, test_m, test_d, k_sh, g_un, a_un, seed=2026)
        res_openset[cname] = {'k_shared': k_sh, 'n_ground': k_sh + g_un, 'n_aerial': k_sh + a_un, 'methods': {}}
        print(f'\n  --- Regime {cname} (shared={k_sh}, n_G={k_sh+g_un}, n_A={k_sh+a_un}) ---', flush=True)
        for m in methods:
            grid = np.linspace(0.02, 0.45, 22) if m.endswith('_ds') else np.linspace(0.30, 0.85, 23)
            best_tau, best_f1 = float(grid[0]), -1.0
            for tau in grid:
                r_cal = eval_scenes(calib_scenes, m, float(tau), g_clip, g_dino, a_clip, a_dino, d_clip, d_dino)
                if r_cal['f1'] > best_f1:
                    best_f1 = r_cal['f1']
                    best_tau = float(tau)
            r_test = eval_scenes(test_scenes, m, best_tau, g_clip, g_dino, a_clip, a_dino, d_clip, d_dino)
            r_test['calib_tau'] = round(best_tau, 4)
            r_test['calib_f1'] = best_f1
            res_openset[cname]['methods'][m] = r_test
            print(f"    {m:10s} | tau={best_tau:.3f} | Test F1={r_test['f1']:5.2f}% (P={r_test['prec']:5.2f}%, R={r_test['rec']:5.2f}%)", flush=True)

    # Check altitude distribution
    alts = data['alt_tags']
    alt_counts = {int(k): int(v) for k, v in zip(*np.unique(alts, return_counts=True))}

    out = {
        'dataset': 'AG-VPReID (CVPR 2025) Official Test Set',
        'n_matched_pids': n,
        'n_aerial_distractor_pids': nd,
        'n_calib_pids': len(calib_m),
        'n_unseen_test_pids': len(test_m),
        'altitude_tag_counts': alt_counts,
        'task1_1459x1459': res_sq,
        'task1b_1459x2918_distractors': res_ext,
        'task2_openset_500scenes': res_openset,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'\n[DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
