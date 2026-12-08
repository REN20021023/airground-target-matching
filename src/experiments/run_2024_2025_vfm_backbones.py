#!/usr/bin/env python3
"""2024 Vision Foundation Model Backbone Benchmark:
Compares 2021-2024 VFM backbones on the EXACT SAME Griffin-25m Held-Out 7 (1,043 frames, 10,742 real
multi-camera RGB crops) and Official Unseen Val 10 (1,490 frames, 11,099 real RGB crops):
  - OpenCLIP ViT-B/32 (ICML 2021) [already cached]
  - DINOv2 ViT-S/14 (TMLR 2024) [already cached]
  - DINOv2-Reg4 ViT-S/14 (Darcet et al., ICLR 2024 - Vision Transformers Need Registers)
  - SigLIP ViT-B/16 (Zhai et al., ICCV 2023/2024 - Sigmoid Loss VLM)
  - Dual-VFM (OpenCLIP + DINOv2) vs Dual-2024 (SigLIP + DINOv2-Reg4)
Evaluates BOTH cross-view AUROC (Raw Cosine vs Dual-Softmax) AND downstream VFM-RC-RE+ alignment F1!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

ROOT = Path('/root/rjy')
for p in (str(ROOT), '/tmp/rjy_work', str(ROOT / 'vfm_exp')):
    if p not in sys.path:
        sys.path.insert(0, p)

from extract_griffin_vfm_features import (  # noqa: E402
    collect_split_records,
    load_camera_calibs,
    project_box_best_cam,
    REL_ROOT,
)
from experiments_real.ch4_budget_history.run_experiment import Config, load_inputs  # noqa: E402
from run_v5_ch3_ch4_calibrated_showdown import prepare_griffin25m_frames  # noqa: E402
from run_v6_comprehensive_audit_suite import load_griffin25m_official_val  # noqa: E402
from run_vfm_multitask_experiments import (  # noqa: E402
    apply_drift_xy,
    compute_metrics,
    eval_vfm_diagnostic,
    match_vfm_rc_re_plus,
)

OUT_JSON = ROOT / 'vfm_exp/vfm_2024_backbones_results.json'


def _crop_one_record(args):
    rec, g_l, g_cc, g_st, a_l, a_cc, a_st = args
    tok = rec['sample_token']
    g_crops, g_areas = [None] * len(rec['g_boxes']), np.zeros(len(rec['g_boxes']), dtype=np.float32)
    a_crops, a_areas = [None] * len(rec['a_boxes']), np.zeros(len(rec['a_boxes']), dtype=np.float32)
    for side_dir, boxes, l_tf, cc, stems, out_c, area_arr in [
        ('vehicle-side', rec['g_boxes'], g_l, g_cc, g_st, g_crops, g_areas),
        ('drone-side', rec['a_boxes'], a_l, a_cc, a_st, a_crops, a_areas),
    ]:
        by_cam: dict[str, list] = {}
        for idx in range(len(boxes)):
            cam, bbox, area = project_box_best_cam(boxes[idx], l_tf, cc)
            if cam is not None and cam in stems:
                by_cam.setdefault(cam, []).append((idx, bbox, area))
        for cam, items in by_cam.items():
            img_p = REL_ROOT / side_dir / 'camera' / cam / f'{stems[cam]}.png'
            if not img_p.exists():
                continue
            with Image.open(img_p) as im:
                im = im.convert('RGB')
                for idx, (x1, y1, x2, y2), area in items:
                    patch = im.crop((x1, y1, x2, y2)).resize((224, 224), Image.BILINEAR)
                    out_c[idx] = np.asarray(patch, dtype=np.uint8)
                    area_arr[idx] = float(area)
    return tok, g_crops, a_crops, g_areas, a_areas


def crop_split_fast(records: list[dict], g_cal, a_cal, workers: int = 24):
    """Parallel 24-worker spawn cropping from local unzipped Griffin-25m PNGs (~30s!)."""
    g_l, g_cc, g_stems = g_cal
    a_l, a_cc, a_stems = a_cal
    tasks = [
        (rec, g_l, g_cc, g_stems.get(rec['sample_token'], {}), a_l, a_cc, a_stems.get(rec['sample_token'], {}))
        for rec in records
    ]
    crops = []
    meta = []
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for tok, g_c, a_c, g_area, a_area in ex.map(_crop_one_record, tasks, chunksize=16):
            g_map = np.full(len(g_c), -1, dtype=np.int32)
            a_map = np.full(len(a_c), -1, dtype=np.int32)
            for i, p in enumerate(g_c):
                if p is not None:
                    g_map[i] = len(crops); crops.append(p)
            for j, p in enumerate(a_c):
                if p is not None:
                    a_map[j] = len(crops); crops.append(p)
            meta.append((tok, g_map, a_map, g_area, a_area))
    return crops, meta


def extract_timm_backbone(crops: list[np.ndarray], model_name: str, batch_size: int = 128, threads: int = 16) -> np.ndarray:
    import torch
    import timm

    torch.set_num_threads(threads)
    t0 = time.time()
    m = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=224)
    m.eval()
    cfg = timm.data.resolve_model_data_config(m)
    mean = torch.tensor(cfg['mean'], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(cfg['std'], dtype=torch.float32).view(1, 3, 1, 1)

    n = len(crops)
    feats = []
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            batch_np = np.stack(crops[i:i + batch_size], axis=0)
            x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - mean) / std
            f = m(x)
            f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            feats.append(f.numpy().astype(np.float32))
    out = np.concatenate(feats, axis=0)
    print(f'  [{model_name}] extracted {out.shape} in {time.time()-t0:.1f}s', flush=True)
    return out


def pack_vfm_map(meta, feat_c: np.ndarray, feat_d: np.ndarray) -> dict[str, dict]:
    vmap = {}
    dc, dd = feat_c.shape[1], feat_d.shape[1]
    for tok, g_map, a_map, g_area, a_area in meta:
        gv = g_map >= 0
        av = a_map >= 0
        gc = np.zeros((len(g_map), dc), dtype=np.float32)
        gd = np.zeros((len(g_map), dd), dtype=np.float32)
        ac = np.zeros((len(a_map), dc), dtype=np.float32)
        ad = np.zeros((len(a_map), dd), dtype=np.float32)
        if gv.any():
            gc[gv] = feat_c[g_map[gv]]
            gd[gv] = feat_d[g_map[gv]]
        if av.any():
            ac[av] = feat_c[a_map[av]]
            ad[av] = feat_d[a_map[av]]
        vmap[tok] = {
            'g_valid': gv, 'a_valid': av,
            'g_clip': gc, 'a_clip': ac,   # slot 1 = SigLIP
            'g_dino': gd, 'a_dino': ad,   # slot 2 = DINOv2-Reg4
            'g_areas': g_area, 'a_areas': a_area,
        }
    return vmap


def eval_backbone_downstream(frames: list[dict], vmap: dict) -> dict:
    res = {}
    for rn, dx, dy, yaw in [('D0', 0.0, 0.0, 0.0), ('D2', 2.0, 1.5, 10.0), ('D2XL', 4.0, 3.0, 22.0), ('D4', 6.4, 4.8, 32.0)]:
        counts = {k: [0, 0, 0] for k in ('SigLIP-only(24)', 'DINOv2-Reg4-only(ICLR24)', 'Dual-2024(SigLIP+Reg4)')}
        for fr in frames:
            g_xy = fr['g_centers'][:, :2]
            a_xy = apply_drift_xy(fr['a_centers'][:, :2], dx, dy, yaw)
            legal = np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :]
            vfm = vmap[fr['token']]
            te = fr['true_edges']
            n_gt = int(fr['n_gt'])
            for k, bb in [('SigLIP-only(24)', 'clip'), ('DINOv2-Reg4-only(ICLR24)', 'dinov2'), ('Dual-2024(SigLIP+Reg4)', 'dual')]:
                pr = set(match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm, backbone=bb)[0])
                tp = len(pr & te); fp = len(pr - te); fn = n_gt - tp
                c = counts[k]
                c[0] += tp; c[1] += fp; c[2] += fn
        res[rn] = {k: compute_metrics(*counts[k], *counts[k]) for k in counts}
    return res


def main():
    t0 = time.time()
    print('[2024 VFM Backbones] Loading Griffin-25m camera calibrations & records...', flush=True)
    g_cal = load_camera_calibs('vehicle-side')
    a_cal = load_camera_calibs('drone-side')
    splits = collect_split_records()

    cfg = Config()
    order_ho, recs_ho, meta_ho, _ = load_inputs(ROOT, None)
    ho_by_sc = prepare_griffin25m_frames(order_ho, recs_ho, meta_ho, cfg)
    for sc, fl in ho_by_sc.items():
        for fr, tok in zip(fl, order_ho[sc]):
            fr['token'] = tok; fr['n_matchable'] = len(fr['true_edges'])
    ho_frames = [fr for fl in ho_by_sc.values() for fr in fl]

    val_by_sc, _ = load_griffin25m_official_val()
    val_frames = [fr for fl in val_by_sc.values() for fr in fl]

    out = {}
    for sp_name, recs, frames in [('heldout7', splits['heldout7'], ho_frames), ('unseen_val10', splits['unseen_val10'], val_frames)]:
        ts = time.time()
        print(f'\n=== {sp_name}: cropping {len(recs)} frames ===', flush=True)
        crops, meta = crop_split_fast(recs, g_cal, a_cal)
        print(f'  Cropped {len(crops)} real RGB patches in {time.time()-ts:.1f}s', flush=True)
        siglip_f = extract_timm_backbone(crops, 'vit_base_patch16_siglip_224', batch_size=128, threads=16)
        reg4_f = extract_timm_backbone(crops, 'vit_small_patch14_reg4_dinov2', batch_size=128, threads=16)
        vmap = pack_vfm_map(meta, siglip_f, reg4_f)
        diag = eval_vfm_diagnostic(frames, vmap)
        ds = eval_backbone_downstream(frames, vmap)
        out[sp_name] = {'diagnostic': diag, 'downstream': ds}
        print(f'  [{sp_name}] SigLIP+DSM AUROC={diag["clip_dual_softmax"]["auroc"]}% (raw {diag["clip_raw_cos"]["auroc"]}%) | '
              f'DINOv2-Reg4+DSM AUROC={diag["dinov2_dual_softmax"]["auroc"]}% (raw {diag["dinov2_raw_cos"]["auroc"]}%) | '
              f'Dual-2024+DSM AUROC={diag["dual_dual_softmax"]["auroc"]}%', flush=True)
        for k in ds['D2XL']:
            print(f'    {k:26s} | D0={ds["D0"][k]["f1"]:5.2f} | D2={ds["D2"][k]["f1"]:5.2f} | D2XL={ds["D2XL"][k]["f1"]:5.2f} | D4={ds["D4"][k]["f1"]:5.2f}', flush=True)

    out['elapsed_s'] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'\n[DONE] Saved {OUT_JSON} in {out["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
