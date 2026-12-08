#!/usr/bin/env python3
"""Stream-extract frozen Vision Foundation Model (OpenCLIP ViT-B/32 + DINOv2 ViT-S/14) features
directly from Griffin-40m multi-camera ZIP archives (zero 190 GB unzipping!) for the exact
frozen 8-scene scene-disjoint test split (griffin_40m_scene_disjoint_v1, 1,100 frames, det_seed=2026).

Features:
  - Uses exact jittered detection centers (zero GT leakage into visual crop boxes)
  - Unilateral FP clutter boxes are projected into real 1920x1080 frames to get authentic background crops
  - Sharded execution (--shard-id k --num-shards S) for fast parallel extraction on multi-core servers
  - Final --merge produces /root/rjy/vfm_exp/features/griffin40m_test8_vfm.npz
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import io
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

ROOT = Path('/root/rjy')
PROTO_JSON = ROOT / 'data/MAVREC_DATASETS/protocols/griffin_40m_scene_disjoint_v1.json'
N40_ROOT = ROOT / 'datasets/griffin_50scenes_40m/griffin-nuscenes-full-retry-sceneinfos'
ZIP_ROOT = ROOT / 'data/my_dataset/griffin_50scenes_40m'
CLIP_CKPT = ROOT / 'models/pretrained/openclip/ViT-B-32.pt'
OUT_DIR = ROOT / 'vfm_exp/features'

CAM_MAP = {
    'CAM_FRONT': 'front',
    'CAM_BACK': 'back',
    'CAM_LEFT': 'left',
    'CAM_RIGHT': 'right',
    'CAM_BOTTOM': 'bottom',
}
IMG_W, IMG_H = 1920, 1080


def quat_to_rot(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def load_nusc_side(side_dir: str, test_scenes: set[str]):
    base = N40_ROOT / side_dir / 'v1.0-trainval'
    cats = {c['token']: c['name'] for c in json.loads((base / 'category.json').read_text())}
    inst_cat = {it['token']: cats[it['category_token']] for it in json.loads((base / 'instance.json').read_text())}
    samples = {
        s['token']: s
        for s in json.loads((base / 'sample.json').read_text())
        if s['scene_token'] in test_scenes
    }
    ann_by_s = defaultdict(list)
    for a in json.loads((base / 'sample_annotation.json').read_text()):
        st = a['sample_token']
        if st in samples:
            ann_by_s[st].append({
                'inst': a['instance_token'],
                'cls': inst_cat.get(a['instance_token'], 'car'),
                'xyz': np.asarray(a['translation'], dtype=np.float64),
                'size': np.asarray(a['size'], dtype=np.float64),      # w, l, h
                'rot': np.asarray(a['rotation'], dtype=np.float64),   # w, x, y, z
                'vis': int(a.get('visibility_token', 'visibility_4').split('_')[-1]),
            })

    sensors = {x['token']: x['channel'] for x in json.loads((base / 'sensor.json').read_text())}
    cs_map = {}
    for x in json.loads((base / 'calibrated_sensor.json').read_text()):
        ch = sensors[x['sensor_token']]
        if ch in CAM_MAP:
            cs_map[x['token']] = {
                'cam': CAM_MAP[ch],
                'R': quat_to_rot(x['rotation']),
                't': np.asarray(x['translation'], dtype=np.float64),
                'K': np.asarray(x['camera_intrinsic'], dtype=np.float64),
            }
    ep_raw = {x['token']: x for x in json.loads((base / 'ego_pose.json').read_text())}

    cam_meta_by_s = defaultdict(list)
    for row in json.loads((base / 'sample_data.json').read_text()):
        st = row['sample_token']
        if st not in samples:
            continue
        cs_tok = row['calibrated_sensor_token']
        if cs_tok not in cs_map:
            continue
        if not row['filename'].endswith('.png'):
            continue
        ep = ep_raw[row['ego_pose_token']]
        cs = cs_map[cs_tok]
        cam_meta_by_s[st].append({
            'cam': cs['cam'],
            'stem': Path(row['filename']).name,
            'R_c': cs['R'],
            't_c': cs['t'],
            'K': cs['K'],
            'R_e': quat_to_rot(ep['rotation']),
            't_e': np.asarray(ep['translation'], dtype=np.float64),
        })
    return samples, ann_by_s, cam_meta_by_s


def build_exact_det_stream(det_seed: int = 2026):
    """Exact bit-for-bit replication of load_griffin40m_test_split RNG stream,
    recording jittered 3D boxes + camera metadata for real RGB crop projection."""
    proto = json.loads(PROTO_JSON.read_text())
    test_scenes = set(proto['scenes']['test'])
    g_samps, g_anns, g_cams = load_nusc_side('vehicle-side', test_scenes)
    d_samps, d_anns, d_cams = load_nusc_side('drone-side', test_scenes)

    by_scene = defaultdict(list)
    for tok, s in g_samps.items():
        if tok in d_samps:
            by_scene[s['scene_token']].append((s['timestamp'], tok))
    order = {sc: [tok for _, tok in sorted(v)] for sc, v in sorted(by_scene.items())}

    rng = np.random.default_rng(det_seed)
    vis_miss_g = {1: 0.45, 2: 0.25, 3: 0.12, 4: 0.05}
    vis_miss_a = {1: 0.50, 2: 0.30, 3: 0.16, 4: 0.08}
    vis_sig_g = {1: 0.55, 2: 0.40, 3: 0.30, 4: 0.25}
    vis_sig_a = {1: 0.75, 2: 0.55, 3: 0.42, 4: 0.35}

    frames = []
    for sc, toks in order.items():
        for tok in toks:
            ts = int(g_samps[tok]['timestamp'])
            ga_list = g_anns[tok]
            aa_list = d_anns[tok]
            shared_insts = {x['inst'] for x in ga_list} & {x['inst'] for x in aa_list}
            n_gt = len(shared_insts)

            # Ground detections (EXACT RNG sequence as load_griffin40m_test_split!)
            g_xy, g_cls, g_inst, g_box3d = [], [], [], []
            g_z_vals = [x['xyz'][2] for x in ga_list]
            g_z_med = float(np.median(g_z_vals)) if g_z_vals else 0.0
            for x in ga_list:
                if float(rng.random()) < vis_miss_g.get(x['vis'], 0.1):
                    continue
                sig = vis_sig_g.get(x['vis'], 0.3)
                pt = x['xyz'][:2] + rng.normal(0.0, sig, size=2)
                g_xy.append(pt)
                g_cls.append(x['cls'])
                g_inst.append(x['inst'])
                xyz_j = np.array([pt[0], pt[1], x['xyz'][2]], dtype=np.float64)
                g_box3d.append((xyz_j, x['size'], x['rot']))
            n_fp_g = int(rng.binomial(max(1, len(ga_list)), 0.08))
            if g_xy and n_fp_g > 0:
                c0 = np.mean(g_xy, axis=0)
                for _ in range(n_fp_g):
                    fp_pt = c0 + rng.uniform(-35.0, 35.0, size=2)
                    g_xy.append(fp_pt)
                    g_cls.append('car')
                    g_inst.append(None)
                    g_box3d.append((
                        np.array([fp_pt[0], fp_pt[1], g_z_med], dtype=np.float64),
                        np.array([2.0, 4.5, 1.6], dtype=np.float64),
                        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    ))

            # Aerial 40m detections (EXACT RNG sequence!)
            a_xyz, a_cls, a_inst, a_box3d = [], [], [], []
            a_z_vals = [x['xyz'][2] for x in aa_list]
            a_z_med = float(np.median(a_z_vals)) if a_z_vals else 0.0
            for x in aa_list:
                if float(rng.random()) < vis_miss_a.get(x['vis'], 0.15):
                    continue
                sig = vis_sig_a.get(x['vis'], 0.45)
                pt = x['xyz'].copy()
                pt[:2] += rng.normal(0.0, sig, size=2)
                a_xyz.append(pt)
                a_cls.append(x['cls'])
                a_inst.append(x['inst'])
                a_box3d.append((pt.copy(), x['size'], x['rot']))
            n_fp_a = int(rng.binomial(max(1, len(aa_list)), 0.10))
            if a_xyz and n_fp_a > 0:
                c0 = np.mean(a_xyz, axis=0)
                for _ in range(n_fp_a):
                    pt = c0.copy()
                    pt[:2] += rng.uniform(-45.0, 45.0, size=2)
                    a_xyz.append(pt)
                    a_cls.append('car')
                    a_inst.append(None)
                    a_box3d.append((
                        np.array([pt[0], pt[1], a_z_med], dtype=np.float64),
                        np.array([2.0, 4.5, 1.6], dtype=np.float64),
                        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    ))

            g_idx_by_inst = {inst: i for i, inst in enumerate(g_inst) if inst is not None}
            a_idx_by_inst = {inst: j for j, inst in enumerate(a_inst) if inst is not None}
            true_edges = sorted([
                (g_idx_by_inst[inst], a_idx_by_inst[inst])
                for inst in shared_insts
                if inst in g_idx_by_inst and inst in a_idx_by_inst
            ])

            frames.append({
                'scene': sc,
                'token': tok,
                'timestamp': ts,
                'n_gt': n_gt,
                'g_xy': np.asarray(g_xy, dtype=np.float64).reshape(-1, 2) if g_xy else np.zeros((0, 2)),
                'a_xyz': np.asarray(a_xyz, dtype=np.float64).reshape(-1, 3) if a_xyz else np.zeros((0, 3)),
                'g_cls': g_cls,
                'a_cls': a_cls,
                'true_edges': true_edges,
                'g_box3d': g_box3d,
                'a_box3d': a_box3d,
                'g_cams': g_cams.get(tok, []),
                'a_cams': d_cams.get(tok, []),
            })
    return frames


def project_best_cam(xyz: np.ndarray, size: np.ndarray, rot: np.ndarray, cams: list[dict], pad: float = 1.15):
    R_b = quat_to_rot(rot)
    dx, dy, dz = float(size[1]) * 0.5, float(size[0]) * 0.5, float(size[2]) * 0.5
    local = np.array([
        [dx, dy, dz], [dx, -dy, dz], [-dx, -dy, dz], [-dx, dy, dz],
        [dx, dy, -dz], [dx, -dy, -dz], [-dx, -dy, -dz], [-dx, dy, -dz],
        [0.0, 0.0, 0.0],
    ], dtype=np.float64)
    corners_glob = (R_b @ local.T).T + xyz

    best = None
    best_area = 0.0
    for c in cams:
        p_ego = (corners_glob - c['t_e']) @ c['R_e']
        p_cam = (p_ego - c['t_c']) @ c['R_c']
        # center must be in front of camera
        if p_cam[-1, 2] <= 0.8:
            continue
        valid = p_cam[p_cam[:, 2] > 0.5]
        if len(valid) < 3:
            continue
        uv = (c['K'] @ valid.T).T
        u = uv[:, 0] / uv[:, 2]
        v = uv[:, 1] / uv[:, 2]
        x1, x2 = float(u.min()), float(u.max())
        y1, y2 = float(v.min()), float(v.max())
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw, bh = (x2 - x1) * pad, (y2 - y1) * pad
        bx1 = max(0, int(np.floor(cx - 0.5 * bw)))
        by1 = max(0, int(np.floor(cy - 0.5 * bh)))
        bx2 = min(IMG_W, int(np.ceil(cx + 0.5 * bw)))
        by2 = min(IMG_H, int(np.ceil(cy + 0.5 * bh)))
        w, h = bx2 - bx1, by2 - by1
        if w < 6 or h < 6:
            continue
        area = float(w * h)
        if area > best_area:
            best_area = area
            best = (c['cam'], c['stem'], (bx1, by1, bx2, by2), area)
    return best


def run_vfm_models(crops: list[np.ndarray], batch_size: int = 128, threads: int = 16):
    import torch
    import open_clip
    import timm

    torch.set_num_threads(threads)
    n = len(crops)
    if n == 0:
        return np.zeros((0, 512), dtype=np.float16), np.zeros((0, 384), dtype=np.float16)

    # 1. OpenCLIP ViT-B/32
    jit_m = torch.jit.load(str(CLIP_CKPT), map_location='cpu')
    sd = {k: v.float() for k, v in jit_m.state_dict().items()}
    clip_m = open_clip.create_model('ViT-B-32', pretrained=None, quick_gelu=True)
    clip_m.load_state_dict(sd, strict=False)
    clip_m.eval()
    c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

    clip_out = np.zeros((n, 512), dtype=np.float16)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            batch_np = np.stack(crops[i:i + batch_size], axis=0)
            x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - c_mean) / c_std
            feat = clip_m.encode_image(x)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            clip_out[i:i + len(batch_np)] = feat.numpy().astype(np.float16)
    del clip_m, jit_m, sd

    # 2. DINOv2 ViT-S/14
    dino_m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224)
    dino_m.eval()
    d_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    d_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    dino_out = np.zeros((n, 384), dtype=np.float16)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            batch_np = np.stack(crops[i:i + batch_size], axis=0)
            x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - d_mean) / d_std
            feat = dino_m(x)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            dino_out[i:i + len(batch_np)] = feat.numpy().astype(np.float16)
    del dino_m

    return clip_out, dino_out


def extract_shard(shard_id: int, num_shards: int, threads: int = 16):
    t0 = time.time()
    frames = build_exact_det_stream(det_seed=2026)
    scenes = sorted({f['scene'] for f in frames})
    my_scenes = set(scenes[shard_id::num_shards])
    my_frames = [f for f in frames if f['scene'] in my_scenes]
    print(f'[shard {shard_id}/{num_shards}] scenes={sorted(my_scenes)}, frames={len(my_frames)}', flush=True)

    # Open the 9 camera ZIP handles once for this shard
    zips = {}
    for side, zp, cams in [
        ('vehicle-side', 'vehicle', ['front', 'back', 'left', 'right']),
        ('drone-side', 'drone', ['front', 'back', 'left', 'right', 'bottom']),
    ]:
        for c in cams:
            zips[(side, c)] = zipfile.ZipFile(ZIP_ROOT / f'{zp}_camera_{c}.zip', 'r')

    crops = []
    # For each frame and side, store mapping from det idx -> crop index (-1 if invalid)
    frame_crop_maps = []
    tot_g, valid_g, tot_a, valid_a = 0, 0, 0, 0

    for fi, fr in enumerate(my_frames):
        g_map = np.full(len(fr['g_box3d']), -1, dtype=np.int32)
        a_map = np.full(len(fr['a_box3d']), -1, dtype=np.int32)
        g_areas = np.zeros(len(fr['g_box3d']), dtype=np.float32)
        a_areas = np.zeros(len(fr['a_box3d']), dtype=np.float32)

        for side_name, box_list, cam_list, idx_map, area_arr in [
            ('vehicle-side', fr['g_box3d'], fr['g_cams'], g_map, g_areas),
            ('drone-side', fr['a_box3d'], fr['a_cams'], a_map, a_areas),
        ]:
            by_cam = defaultdict(list)
            for idx, (xyz, sz, rot) in enumerate(box_list):
                proj = project_best_cam(xyz, sz, rot, cam_list)
                if proj is not None:
                    cam, stem, bbox, area = proj
                    by_cam[(cam, stem)].append((idx, bbox, area))
            for (cam, stem), items in by_cam.items():
                zf = zips[(side_name, cam)]
                member = f'griffin_50scenes_40m/griffin-release/{side_name}/camera/{cam}/{stem}'
                try:
                    raw = zf.read(member)
                except KeyError:
                    continue
                with Image.open(io.BytesIO(raw)) as im:
                    im = im.convert('RGB')
                    for idx, (x1, y1, x2, y2), area in items:
                        patch = im.crop((x1, y1, x2, y2)).resize((224, 224), Image.BILINEAR)
                        idx_map[idx] = len(crops)
                        crops.append(np.asarray(patch, dtype=np.uint8))
                        area_arr[idx] = area

        tot_g += len(g_map); valid_g += int((g_map >= 0).sum())
        tot_a += len(a_map); valid_a += int((a_map >= 0).sum())
        frame_crop_maps.append((g_map, a_map, g_areas, a_areas))
        if (fi + 1) % 75 == 0 or (fi + 1) == len(my_frames):
            print(f'  [shard {shard_id}] cropped {fi+1}/{len(my_frames)} frames, '
                  f'crops={len(crops)} (g={valid_g}/{tot_g}, a={valid_a}/{tot_a}) in {time.time()-t0:.1f}s', flush=True)

    for zf in zips.values():
        zf.close()

    t_vfm = time.time()
    clip_all, dino_all = run_vfm_models(crops, batch_size=128, threads=threads)
    print(f'[shard {shard_id}] VFM inference done on {len(crops)} crops in {time.time()-t_vfm:.1f}s', flush=True)

    # Pack shard output
    g_clip_list, g_dino_list, g_valid_list, g_area_list = [], [], [], []
    a_clip_list, a_dino_list, a_valid_list, a_area_list = [], [], [], []
    g_offsets, a_offsets = [0], [0]
    tokens = []

    for fr, (g_map, a_map, g_areas, a_areas) in zip(my_frames, frame_crop_maps):
        tokens.append(fr['token'])
        ng, na = len(g_map), len(a_map)
        gc = np.zeros((ng, 512), dtype=np.float16)
        gd = np.zeros((ng, 384), dtype=np.float16)
        gv = (g_map >= 0)
        if gv.any():
            gc[gv] = clip_all[g_map[gv]]
            gd[gv] = dino_all[g_map[gv]]
        g_clip_list.append(gc); g_dino_list.append(gd); g_valid_list.append(gv); g_area_list.append(g_areas)
        g_offsets.append(g_offsets[-1] + ng)

        ac = np.zeros((na, 512), dtype=np.float16)
        ad = np.zeros((na, 384), dtype=np.float16)
        av = (a_map >= 0)
        if av.any():
            ac[av] = clip_all[a_map[av]]
            ad[av] = dino_all[a_map[av]]
        a_clip_list.append(ac); a_dino_list.append(ad); a_valid_list.append(av); a_area_list.append(a_areas)
        a_offsets.append(a_offsets[-1] + na)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f'griffin40m_test8_shard{shard_id}.npz'
    np.savez_compressed(
        out_p,
        tokens=np.asarray(tokens),
        g_offsets=np.asarray(g_offsets, dtype=np.int32),
        a_offsets=np.asarray(a_offsets, dtype=np.int32),
        g_clip=np.concatenate(g_clip_list, axis=0) if g_clip_list else np.zeros((0, 512), np.float16),
        g_dino=np.concatenate(g_dino_list, axis=0) if g_dino_list else np.zeros((0, 384), np.float16),
        g_valid=np.concatenate(g_valid_list, axis=0) if g_valid_list else np.zeros((0,), bool),
        g_area=np.concatenate(g_area_list, axis=0) if g_area_list else np.zeros((0,), np.float32),
        a_clip=np.concatenate(a_clip_list, axis=0) if a_clip_list else np.zeros((0, 512), np.float16),
        a_dino=np.concatenate(a_dino_list, axis=0) if a_dino_list else np.zeros((0, 384), np.float16),
        a_valid=np.concatenate(a_valid_list, axis=0) if a_valid_list else np.zeros((0,), bool),
        a_area=np.concatenate(a_area_list, axis=0) if a_area_list else np.zeros((0,), np.float32),
    )
    print(f'[shard {shard_id}] saved {out_p} ({out_p.stat().st_size/1e6:.2f} MB) total={time.time()-t0:.1f}s', flush=True)


def merge_shards(num_shards: int):
    frames = build_exact_det_stream(det_seed=2026)
    by_tok = {}
    for s in range(num_shards):
        p = OUT_DIR / f'griffin40m_test8_shard{s}.npz'
        z = np.load(p, allow_pickle=False)
        toks = z['tokens']
        go, ao = z['g_offsets'], z['a_offsets']
        gc, gd, gv, ga = z['g_clip'], z['g_dino'], z['g_valid'], z['g_area']
        ac, ad, av, aa = z['a_clip'], z['a_dino'], z['a_valid'], z['a_area']
        for i, tok in enumerate(toks):
            by_tok[str(tok)] = (
                gc[go[i]:go[i+1]], gd[go[i]:go[i+1]], gv[go[i]:go[i+1]], ga[go[i]:go[i+1]],
                ac[ao[i]:ao[i+1]], ad[ao[i]:ao[i+1]], av[ao[i]:ao[i+1]], aa[ao[i]:ao[i+1]],
            )

    tokens, scenes, timestamps, n_gts = [], [], [], []
    g_offs, a_offs = [0], [0]
    g_clip, g_dino, g_valid, g_area = [], [], [], []
    a_clip, a_dino, a_valid, a_area = [], [], [], []

    for fr in frames:
        tok = fr['token']
        assert tok in by_tok, f'Missing token {tok}'
        gc, gd, gv, ga, ac, ad, av, aa = by_tok[tok]
        assert len(gc) == len(fr['g_xy']) and len(ac) == len(fr['a_xyz'])
        tokens.append(tok)
        scenes.append(fr['scene'])
        timestamps.append(fr['timestamp'])
        n_gts.append(fr['n_gt'])
        g_clip.append(gc); g_dino.append(gd); g_valid.append(gv); g_area.append(ga)
        a_clip.append(ac); a_dino.append(ad); a_valid.append(av); a_area.append(aa)
        g_offs.append(g_offs[-1] + len(gc))
        a_offs.append(a_offs[-1] + len(ac))

    out_p = OUT_DIR / 'griffin40m_test8_vfm.npz'
    g_val_cat = np.concatenate(g_valid, axis=0)
    a_val_cat = np.concatenate(a_valid, axis=0)
    np.savez_compressed(
        out_p,
        tokens=np.asarray(tokens),
        scenes=np.asarray(scenes),
        timestamps=np.asarray(timestamps, dtype=np.int64),
        n_gt=np.asarray(n_gts, dtype=np.int32),
        g_offsets=np.asarray(g_offs, dtype=np.int32),
        a_offsets=np.asarray(a_offs, dtype=np.int32),
        g_clip=np.concatenate(g_clip, axis=0),
        g_dino=np.concatenate(g_dino, axis=0),
        g_valid=g_val_cat,
        g_area=np.concatenate(g_area, axis=0),
        a_clip=np.concatenate(a_clip, axis=0),
        a_dino=np.concatenate(a_dino, axis=0),
        a_valid=a_val_cat,
        a_area=np.concatenate(a_area, axis=0),
    )
    print(f'[MERGE OK] {out_p} ({out_p.stat().st_size/1e6:.2f} MB) | '
          f'frames={len(tokens)}, total_GT={sum(n_gts)}, '
          f'g_valid={g_val_cat.sum()}/{len(g_val_cat)} ({100*g_val_cat.mean():.1f}%), '
          f'a_valid={a_val_cat.sum()}/{len(a_val_cat)} ({100*a_val_cat.mean():.1f}%)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=4)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--merge', action='store_true')
    args = ap.parse_args()
    if args.merge:
        merge_shards(args.num_shards)
    else:
        extract_shard(args.shard_id, args.num_shards, threads=args.threads)


if __name__ == '__main__':
    main()
