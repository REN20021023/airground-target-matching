#!/usr/bin/env python3
"""Extract frozen Vision Foundation Model (OpenCLIP ViT-B/32 + DINOv2 ViT-S/14) visual features
for real multi-camera RGB crops of every 3D detection box on Griffin-25m:
  - 5-scene DEV set (745 frames)
  - 7-scene HELD-OUT TEST set (1,043 frames)
  - 10-scene OFFICIAL UNSEEN VAL set (1,490 frames, zero detector training overlap)

Zero fine-tuning, strictly frozen pretrained VFM backbones, 100% causal (per-frame RGB crops only).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

ROOT = Path('/root/rjy')
NUSC_ROOT = ROOT / 'datasets/griffin_50scenes_25m/griffin-nuscenes'
REL_ROOT = ROOT / 'datasets/griffin_50scenes_25m/griffin-release'
CLIP_CKPT = ROOT / 'models/pretrained/openclip/ViT-B-32.pt'
OUT_DIR = ROOT / 'vfm_exp/features'

RECORDS_JSONL = (
    ROOT / 'runs/TopologyRelations/PersonTopology_MAVREC/module1_method_agent/'
    'predicted_box_protocol_20260711/predicted_box_protocol_full_filtered.jsonl'
)
OFFICIAL_SPLIT_JSON = (
    ROOT / 'runs/TopologyRelations/PersonTopology_MAVREC/official_repro/repos/'
    'Griffin_official_api_snapshot/data/split_datas/griffin_50scenes_25m.json'
)
VAL_PKL_DIR = ROOT / 'runs/griffin_50scenes_25m_reproduction_20260711/upload_griffin_50scenes_25m/pkls'

DEV5_SCENES = {'scene_1', 'scene_7', 'scene_14', 'scene_25', 'scene_40'}  # will verify dynamically from jsonl split=='calib'
HELDOUT7_SCENES = {'scene_2', 'scene_15', 'scene_26', 'scene_27', 'scene_29', 'scene_38', 'scene_42'}

CAM_MAP = {
    'CAM_FRONT': 'front',
    'CAM_BACK': 'back',
    'CAM_LEFT': 'left',
    'CAM_RIGHT': 'right',
    'CAM_BOTTOM': 'bottom',
}
IMG_W, IMG_H = 1920, 1080


def load_camera_calibs(side_dir: str) -> tuple[dict, dict, dict[str, dict[str, str]]]:
    """Load LIDAR_TOP extrinsic, all camera extrinsics/intrinsics, and sample_token -> {cam: stem}."""
    p = NUSC_ROOT / side_dir / 'v1.0-trainval'
    sensors = {x['token']: x['channel'] for x in json.loads((p / 'sensor.json').read_text())}
    cal = {x['token']: x for x in json.loads((p / 'calibrated_sensor.json').read_text())}
    lidar_tf = None
    cam_calibs = {}
    for x in cal.values():
        ch = sensors[x['sensor_token']]
        R = Rotation.from_quat(np.roll(x['rotation'], -1)).as_matrix()
        t = np.asarray(x['translation'], dtype=np.float64)
        if ch == 'LIDAR_TOP':
            lidar_tf = (R, t)
        elif ch in CAM_MAP:
            cam_calibs[CAM_MAP[ch]] = {
                'R': R,
                't': t,
                'K': np.asarray(x['camera_intrinsic'], dtype=np.float64),
            }
    assert lidar_tf is not None and cam_calibs, f'Missing calibs in {side_dir}'

    tok_to_cam_stem: dict[str, dict[str, str]] = defaultdict(dict)
    for row in json.loads((p / 'sample_data.json').read_text()):
        if not row.get('is_key_frame'):
            continue
        ch = sensors[cal[row['calibrated_sensor_token']]['sensor_token']]
        if ch in CAM_MAP:
            stem = Path(row['filename']).stem
            tok_to_cam_stem[row['sample_token']][CAM_MAP[ch]] = stem
    return lidar_tf, cam_calibs, dict(tok_to_cam_stem)


def box7_corners_lidar(box7: np.ndarray) -> np.ndarray:
    """Return 8 corners (8, 3) + center (1, 3) = (9, 3) in LIDAR_TOP frame."""
    x, y, z, dx, dy, dz, yaw = [float(v) for v in box7]
    hx, hy, hz = dx * 0.5, dy * 0.5, dz * 0.5
    local = np.array([
        [ hx,  hy,  hz], [ hx, -hy,  hz], [-hx, -hy,  hz], [-hx,  hy,  hz],
        [ hx,  hy, -hz], [ hx, -hy, -hz], [-hx, -hy, -hz], [-hx,  hy, -hz],
        [0.0, 0.0, 0.0],
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return local @ Rz.T + np.array([x, y, z], dtype=np.float64)


def project_box_best_cam(box7: np.ndarray, lidar_tf, cam_calibs: dict) -> tuple[str | None, tuple[int, int, int, int] | None, float]:
    """Project a LIDAR_TOP box7 into all cameras of one side and pick the best visible crop."""
    pts_l = box7_corners_lidar(box7)
    R_l, t_l = lidar_tf
    pts_ego = pts_l @ R_l.T + t_l

    best_cam = None
    best_bbox = None
    best_area = 0.0

    for cam_name, cb in cam_calibs.items():
        pts_cam = (pts_ego - cb['t']) @ cb['R']  # R_cam2ego.T applied to column vectors
        center_cam = pts_cam[8]
        if center_cam[2] <= 0.8:
            continue
        # Project center first to ensure box is roughly in camera frustum
        c_uv = cb['K'] @ center_cam
        cu, cv = c_uv[0] / c_uv[2], c_uv[1] / c_uv[2]
        if not (-120.0 <= cu <= IMG_W + 120.0 and -120.0 <= cv <= IMG_H + 120.0):
            continue
        valid_corners = pts_cam[:8][pts_cam[:8, 2] > 0.4]
        if len(valid_corners) < 3:
            continue
        uv = valid_corners @ cb['K'].T
        us = uv[:, 0] / uv[:, 2]
        vs = uv[:, 1] / uv[:, 2]
        x1, x2 = float(np.min(us)), float(np.max(us))
        y1, y2 = float(np.min(vs)), float(np.max(vs))
        # Expand 15% context margin
        bw, bh = x2 - x1, y2 - y1
        x1 = max(0, int(math.floor(x1 - 0.15 * bw)))
        y1 = max(0, int(math.floor(y1 - 0.15 * bh)))
        x2 = min(IMG_W, int(math.ceil(x2 + 0.15 * bw)))
        y2 = min(IMG_H, int(math.ceil(y2 + 0.15 * bh)))
        w, h = x2 - x1, y2 - y1
        if w < 10 or h < 10:
            continue
        # Penalize heavily clipped boxes slightly so centered cameras win
        in_frame = 1.0 if (0 <= cu < IMG_W and 0 <= cv < IMG_H) else 0.5
        score = w * h * in_frame
        if score > best_area:
            best_area = score
            best_cam = cam_name
            best_bbox = (x1, y1, x2, y2)

    return best_cam, best_bbox, best_area


def _crop_frame_worker(task):
    """Worker: crop all targets of one (side, sample_token) into resized 224x224 RGB bytes."""
    side_dir, sample_token, cam_stems, boxes, lidar_tf, cam_calibs = task
    n = len(boxes)
    crops = [None] * n
    cams = [''] * n
    areas = [0.0] * n
    # Group projections by camera so each PNG is opened at most once per frame!
    by_cam = defaultdict(list)
    for idx in range(n):
        cam, bbox, area = project_box_best_cam(boxes[idx], lidar_tf, cam_calibs)
        if cam is not None and cam in cam_stems:
            by_cam[cam].append((idx, bbox, area))
    for cam, items in by_cam.items():
        img_p = REL_ROOT / side_dir / 'camera' / cam / f'{cam_stems[cam]}.png'
        if not img_p.exists():
            continue
        with Image.open(img_p) as im:
            im = im.convert('RGB')
            for idx, (x1, y1, x2, y2), area in items:
                patch = im.crop((x1, y1, x2, y2)).resize((224, 224), Image.BILINEAR)
                crops[idx] = np.asarray(patch, dtype=np.uint8)
                cams[idx] = cam
                areas[idx] = float(area)
    return sample_token, crops, cams, areas


def collect_split_records():
    """Load dev5, heldout7 (from jsonl) and unseen_val10 (from official val pkls)."""
    import torch  # safe inside vfm_env!

    splits = {'dev5': [], 'heldout7': [], 'unseen_val10': []}
    with open(RECORDS_JSONL, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            sc = r['scene_token']
            sp = r['split']
            if sp == 'calib':
                target_split = 'dev5'
            elif sc in HELDOUT7_SCENES:
                target_split = 'heldout7'
            else:
                continue
            g_boxes = np.asarray([t['box7'] for t in r['ground']['targets']], dtype=np.float64).reshape(-1, 7)
            a_boxes = np.asarray([t['box7'] for t in r['aerial']['targets']], dtype=np.float64).reshape(-1, 7)
            splits[target_split].append({
                'sample_token': r['sample_token'],
                'scene_token': sc,
                'g_boxes': g_boxes,
                'a_boxes': a_boxes,
            })

    # Official Unseen Val (10 scenes, 1,490 frames)
    sys.path.insert(0, '/tmp/rjy_work')
    from run_v6_comprehensive_audit_suite import _load_pkl  # noqa: E402
    official_split = json.loads(OFFICIAL_SPLIT_JSON.read_text(encoding='utf-8'))['batch_split']
    v_map = {r['token']: r for r in _load_pkl(VAL_PKL_DIR / 'results_vehicle_single.pkl')}
    d_map = {r['token']: r for r in _load_pkl(VAL_PKL_DIR / 'results_drone_side_single.pkl')}
    p = NUSC_ROOT / 'vehicle-side/v1.0-trainval'
    samples = {x['token']: x for x in json.loads((p / 'sample.json').read_text())}
    scenes = {x['token']: x for x in json.loads((p / 'scene.json').read_text())}
    val_sc = {tok: x['name'] for tok, x in scenes.items() if x['name'] in official_split['val']}
    for t, info in sorted(samples.items(), key=lambda kv: kv[1]['timestamp']):
        if info['scene_token'] not in val_sc:
            continue
        fg, fa = v_map[t], d_map[t]
        gb = np.asarray(fg['boxes_3d'].tensor, dtype=np.float64)[:, :7].reshape(-1, 7)
        ab = np.asarray(fa['boxes_3d'].tensor, dtype=np.float64)[:, :7].reshape(-1, 7)
        splits['unseen_val10'].append({
            'sample_token': t,
            'scene_token': val_sc[info['scene_token']],
            'g_boxes': gb,
            'a_boxes': ab,
        })
    return splits


def extract_features_for_crops(crops_list: list[np.ndarray], model_kind: str, batch_size: int = 128) -> np.ndarray:
    """Single-process multi-threaded VFM extraction (zero fork-OpenMP deadlock, NUMA-friendly 16 threads)."""
    import torch
    torch.set_num_threads(16)
    n = len(crops_list)
    t0 = time.time()
    if model_kind == 'clip':
        import open_clip
        jit_m = torch.jit.load(str(CLIP_CKPT), map_location='cpu')
        sd = {k: v.float() for k, v in jit_m.state_dict().items()}
        model = open_clip.create_model('ViT-B-32', pretrained=None, quick_gelu=True)
        model.load_state_dict(sd, strict=False)
        model.eval()
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        dim = 512
    elif model_kind == 'dinov2':
        import timm
        model = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224)
        model.eval()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        dim = 384
    else:
        raise ValueError(model_kind)

    out = np.zeros((n, dim), dtype=np.float16)
    t_inf = time.time()
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            batch_np = np.stack(crops_list[i:i + batch_size], axis=0)
            x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - mean) / std
            feat = model.encode_image(x) if model_kind == 'clip' else model(x)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            out[i:i + len(batch_np)] = feat.numpy().astype(np.float16)
            done = min(i + batch_size, n)
            if (i // batch_size) % 15 == 0 or done >= n:
                dt = max(time.time() - t_inf, 1e-3)
                print(f'  [{model_kind}] {done}/{n} ({done/dt:.1f} crops/s, {dt:.1f}s)', flush=True)
    return out


def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('Loading camera calibrations for vehicle-side & drone-side...', flush=True)
    v_lidar, v_cams, v_stems = load_camera_calibs('vehicle-side')
    d_lidar, d_cams, d_stems = load_camera_calibs('drone-side')
    splits = collect_split_records()
    for sp, recs in splits.items():
        print(f'Split {sp}: {len(recs)} frames, g_dets={sum(len(r["g_boxes"]) for r in recs)}, a_dets={sum(len(r["a_boxes"]) for r in recs)}', flush=True)

    # Check if DINOv2 can load cleanly
    has_dinov2 = False
    try:
        import timm
        _m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224)
        del _m
        has_dinov2 = True
        print('DINOv2 vit_small_patch14_dinov2.lvd142m loaded OK!', flush=True)
    except Exception as e:
        print(f'WARNING: DINOv2 load failed ({e}), will proceed with OpenCLIP ViT-B/32 only.', flush=True)

    summary = {'has_dinov2': has_dinov2, 'splits': {}}

    for sp, recs in splits.items():
        print(f'\n=== Processing split: {sp} ({len(recs)} frames) ===', flush=True)
        # Parallel crop extraction for both sides
        g_tasks = [('vehicle-side', r['sample_token'], v_stems.get(r['sample_token'], {}), r['g_boxes'], v_lidar, v_cams) for r in recs]
        a_tasks = [('drone-side', r['sample_token'], d_stems.get(r['sample_token'], {}), r['a_boxes'], d_lidar, d_cams) for r in recs]

        t0 = time.time()
        with ProcessPoolExecutor(max_workers=32, mp_context=mp.get_context('spawn')) as ex:
            g_res = list(ex.map(_crop_frame_worker, g_tasks, chunksize=16))
            a_res = list(ex.map(_crop_frame_worker, a_tasks, chunksize=16))
        print(f'  Cropped {len(recs)} frames (both views) in {time.time()-t0:.1f}s', flush=True)

        # Flatten valid crops for fast batched VFM inference
        all_crops = []
        side_meta = {}
        for side_key, res_list in [('ground', g_res), ('aerial', a_res)]:
            offsets = [0]
            valid_indices = []
            flat_valid = []
            flat_areas = []
            cam_counts = Counter()
            toks = []
            for tok, crops, cams, areas in res_list:
                toks.append(tok)
                for c_img, c_name, c_area in zip(crops, cams, areas):
                    if c_img is not None:
                        valid_indices.append(len(all_crops))
                        all_crops.append(c_img)
                        flat_valid.append(True)
                        flat_areas.append(c_area)
                        cam_counts[c_name] += 1
                    else:
                        valid_indices.append(-1)
                        flat_valid.append(False)
                        flat_areas.append(0.0)
                offsets.append(len(flat_valid))
            side_meta[side_key] = {
                'tokens': toks,
                'offsets': np.asarray(offsets, dtype=np.int32),
                'valid_indices': np.asarray(valid_indices, dtype=np.int32),
                'valid': np.asarray(flat_valid, dtype=bool),
                'areas': np.asarray(flat_areas, dtype=np.float32),
                'cam_counts': dict(cam_counts),
            }
            cov = 100.0 * sum(flat_valid) / max(len(flat_valid), 1)
            med_px = float(np.sqrt(np.median([a for a in flat_areas if a > 0]))) if any(flat_valid) else 0.0
            print(f'  {side_key}: valid={sum(flat_valid)}/{len(flat_valid)} ({cov:.1f}%), median_side={med_px:.1f}px, cams={dict(cam_counts)}', flush=True)

        # Extract OpenCLIP ViT-B/32
        clip_all = extract_features_for_crops(all_crops, 'clip', batch_size=256)
        dino_all = extract_features_for_crops(all_crops, 'dinov2', batch_size=256) if has_dinov2 else None

        # Scatter into per-side aligned arrays matching exact detection indexing!
        save_dict = {}
        for side_key in ('ground', 'aerial'):
            m = side_meta[side_key]
            n_tot = len(m['valid'])
            c_arr = np.zeros((n_tot, 512), dtype=np.float16)
            vi = m['valid_indices']
            ok = vi >= 0
            c_arr[ok] = clip_all[vi[ok]]
            save_dict[f'{side_key}_tokens'] = np.asarray(m['tokens'])
            save_dict[f'{side_key}_offsets'] = m['offsets']
            save_dict[f'{side_key}_valid'] = m['valid']
            save_dict[f'{side_key}_areas'] = m['areas']
            save_dict[f'{side_key}_clip'] = c_arr
            if dino_all is not None:
                d_arr = np.zeros((n_tot, 384), dtype=np.float16)
                d_arr[ok] = dino_all[vi[ok]]
                save_dict[f'{side_key}_dino'] = d_arr

        npz_path = OUT_DIR / f'griffin25m_{sp}_vfm.npz'
        np.savez_compressed(npz_path, **save_dict)
        print(f'  Saved {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)', flush=True)
        summary['splits'][sp] = {
            'frames': len(recs),
            'ground_valid': int(side_meta['ground']['valid'].sum()),
            'ground_total': int(len(side_meta['ground']['valid'])),
            'aerial_valid': int(side_meta['aerial']['valid'].sum()),
            'aerial_total': int(len(side_meta['aerial']['valid'])),
            'ground_cams': side_meta['ground']['cam_counts'],
            'aerial_cams': side_meta['aerial']['cam_counts'],
            'npz': str(npz_path),
        }

    summary['total_seconds'] = round(time.time() - t_start, 2)
    (OUT_DIR / 'vfm_extraction_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'\nDONE ALL SPLITS in {summary["total_seconds"]}s!', flush=True)


if __name__ == '__main__':
    main()
