#!/usr/bin/env python3
"""v6.0 Comprehensive Scientific Strengthening Suite (Zero-GPU, CPU-Reproducible):
Directly addresses all 5 blind-review plausibility questions:
  1) Dual-view matchable GT recall ceiling & conditional F1 on Griffin-25m (7-scene held-out, 32-scene, AND 10-scene Official Unseen val).
  2) Genuinely Unseen Official Griffin-25m val (10 scenes, 1,490 frames, ZERO detector training overlap):
       - Ch 3 Single-Frame 10-Method Frontier Comparison (D0..D4) + 8-Arm Ablation (Full & Conditional F1/P/R)
       - Ch 4 Sequential 10-Method Same-Frontend (RC + X) Showdown (R0, R1, R2, R3, R5, R6) + 10-Scene LOSO
  3) Fair RANSAC-2Pt & RANSAC+SafeGate Multi-Seed (5 seeds) & High-Budget / Iso-Time Curves (iters = 200, 500, 1000, 2000)
     with exact valid-hypothesis counts on BOTH Griffin-25m Official Unseen val and V2U4Real/val at D2XL.
  4) V2U4Real/val Integrity & Robustness Audits:
       - Dual-side independent random input-order permutation test (3 seeds) verifying invariance to raw ID order
       - Simulated detector-degradation stress (miss rate + xy localization noise + FP clutter, 3 seeds) at D2XL
       - Evaluation link radius sensitivity (r_gt = 1.5, 2.0, 2.5 m) at D0 & D2XL
  5) Griffin-40m fixed real-GT-ID CV-Switch-Proxy audit (replacing frame-local array-index keys with true instance_token).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import io
import json
import math
from pathlib import Path
import pickle
import statistics
import struct
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path('/root/rjy')
for p in (str(ROOT), '/tmp/rjy_work'):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments_real.ch4_budget_history.run_experiment import (
    Config, Detections, Tracker, load_inputs, reference_side, side_links, detections,
)
from run_ch3_real_and_stress import perturb_aerial_centers
from run_ch3_rc_re_breakthrough import (
    apply_rigid_2d, fast_partial_assignment, fit_rigid_2d, match_point_icp,
    match_spectral_gm, rigid_consensus_calibrate,
)
from run_ch3_v4_frontier_suite import (
    match_gnc_tls, match_mac_clique, match_ransac_2pt, match_rrwm_gm,
    rigid_consensus_disentangled,
)
from run_v5_ch3_ch4_calibrated_showdown import (
    _eval_safety_gate, eval_same_frontend_stream, match_ransac_2pt_safegate, summarize_sf,
)
from run_v5_v2u4real_realworld_suite import (
    load_v2u4real_val, match_sinkhorn_ot, V2U_ROOT, x_to_world, norm_cls,
)
from run_griffin40m_ch4_multibaseline_suite import SimpleObsWrapper

CLASSES = ['car', 'bicycle', 'pedestrian']


# ---------- Pure-Python Torch-Free Unpickler for Griffin Official val pkls ----------
class _FakeLiDARBoxes:
    def __init__(self, *args, **kwargs):
        pass


class _FakeStorage:
    def __init__(self, arr):
        self.arr = arr


def _load_from_bytes(b: bytes):
    bio = io.BytesIO(b)
    pickle.load(bio)
    pickle.load(bio)
    pickle.load(bio)

    class _SUnp(pickle.Unpickler):
        def find_class(self, mod, name):
            return name if name.endswith('Storage') else super().find_class(mod, name)

        def persistent_load(self, pid):
            return pid

    st = _SUnp(bio).load()
    pickle.load(bio)
    dt = {
        'FloatStorage': np.float32, 'DoubleStorage': np.float64,
        'LongStorage': np.int64, 'IntStorage': np.int32,
        'BoolStorage': np.bool_, 'ByteStorage': np.uint8,
        'HalfStorage': np.float16,
    }[st[1]]
    n = struct.unpack('<q', bio.read(8))[0]
    return _FakeStorage(np.frombuffer(bio.read(n * np.dtype(dt).itemsize), dtype=dt).copy())


def _rebuild_tensor_v2(storage, offset, size, stride, rg, bh):
    arr = storage.arr
    if len(size) == 0:
        return arr[offset]
    return np.lib.stride_tricks.as_strided(
        arr[offset:], shape=tuple(size),
        strides=tuple(s * arr.dtype.itemsize for s in stride),
    ).copy()


class _TorchFreeUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if name == 'LiDARInstance3DBoxes':
            return _FakeLiDARBoxes
        if name == '_load_from_bytes':
            return _load_from_bytes
        if name == '_rebuild_tensor_v2':
            return _rebuild_tensor_v2
        if mod == 'collections' and name == 'OrderedDict':
            from collections import OrderedDict
            return OrderedDict
        return super().find_class(mod, name)


def _load_pkl(path: Path):
    with open(path, 'rb') as f:
        return _TorchFreeUnpickler(f).load()


# ---------- Load Official Unseen Griffin-25m val (10 scenes, 1,490 frames) ----------
def load_griffin25m_official_val() -> tuple[dict[str, list[dict]], dict]:
    data_dir = ROOT / 'datasets/griffin_50scenes_25m/griffin-nuscenes'
    split = json.loads((
        ROOT / 'runs/TopologyRelations/PersonTopology_MAVREC/official_repro/repos/'
        'Griffin_official_api_snapshot/data/split_datas/griffin_50scenes_25m.json'
    ).read_text(encoding='utf-8'))['batch_split']
    pkl_dir = ROOT / 'runs/griffin_50scenes_25m_reproduction_20260711/upload_griffin_50scenes_25m/pkls'
    v_map = {r['token']: r for r in _load_pkl(pkl_dir / 'results_vehicle_single.pkl')}
    d_map = {r['token']: r for r in _load_pkl(pkl_dir / 'results_drone_side_single.pkl')}
    assert set(v_map) == set(d_map), 'Vehicle and drone val pkl tokens differ!'

    def load_side(side_dir: str):
        p = data_dir / side_dir / 'v1.0-trainval'
        samples = {x['token']: x for x in json.loads((p / 'sample.json').read_text(encoding='utf-8'))}
        scenes = {x['token']: x for x in json.loads((p / 'scene.json').read_text(encoding='utf-8'))}
        val_sc = {tok: x for tok, x in scenes.items() if x['name'] in split['val']}
        val_toks = {t for t, x in samples.items() if x['scene_token'] in val_sc}
        sensors = {x['token']: x['channel'] for x in json.loads((p / 'sensor.json').read_text(encoding='utf-8'))}
        cal = {x['token']: x for x in json.loads((p / 'calibrated_sensor.json').read_text(encoding='utf-8'))}
        pose = {x['token']: x for x in json.loads((p / 'ego_pose.json').read_text(encoding='utf-8'))}
        transforms = {}
        for row in json.loads((p / 'sample_data.json').read_text(encoding='utf-8')):
            t = row['sample_token']
            if t not in val_toks or not row['is_key_frame']:
                continue
            cs = cal[row['calibrated_sensor_token']]
            if sensors[cs['sensor_token']] != 'LIDAR_TOP':
                continue
            e = pose[row['ego_pose_token']]
            rc = Rotation.from_quat(np.roll(cs['rotation'], -1)).as_matrix()
            re = Rotation.from_quat(np.roll(e['rotation'], -1)).as_matrix()
            transforms[t] = (re @ rc, re @ np.asarray(cs['translation'], dtype=np.float64) + np.asarray(e['translation'], dtype=np.float64))
        gt = defaultdict(list)
        for ann in json.loads((p / 'sample_annotation.json').read_text(encoding='utf-8')):
            t = ann['sample_token']
            if t not in val_toks:
                continue
            rot, trans = transforms[t]
            loc_l = (np.asarray(ann['translation'], dtype=np.float64) - trans) @ rot
            w, l, h = [float(x) for x in ann['size']]
            rl = rot.T @ Rotation.from_quat(np.roll(ann['rotation'], -1)).as_matrix()
            yaw_mmdet = -float(np.arctan2(rl[1, 0], rl[0, 0])) - math.pi / 2.0
            cls = ann['category_token'].removeprefix('category_')
            gt[t].append((ann['instance_token'], cls, [loc_l[0], loc_l[1], loc_l[2], w, l, h, yaw_mmdet]))
        return samples, val_sc, val_toks, transforms, gt

    gs, gsc, gtoks, gtr, ggt = load_side('vehicle-side')
    _, _, _, atr, agt = load_side('drone-side')
    assert gtoks == set(v_map), f'Expected exact 1490 val tokens, got {len(gtoks)} vs {len(v_map)}'

    cfg = Config()
    frames_by_scene = {}
    tot_gt = tot_matchable = tot_g = tot_a = 0
    per_scene = {}

    for sc_tok, sc_info in sorted(gsc.items(), key=lambda kv: kv[1]['name']):
        sc_name = sc_info['name']
        sc_tokens = sorted(
            [t for t in gtoks if gs[t]['scene_token'] == sc_tok],
            key=lambda t: gs[t]['timestamp'],
        )
        tr_g, tr_a = Tracker('g', cfg), Tracker('a', cfg)
        flist = []
        s_gt = s_match = s_g = s_a = 0
        for t in sc_tokens:
            time_us = int(gs[t]['timestamp'])
            fg, fa = v_map[t], d_map[t]
            gb = np.asarray(fg['boxes_3d'].tensor, dtype=np.float64)[:, :7]
            gl = tuple(CLASSES[int(x)] for x in fg['labels_3d'])
            ab = np.asarray(fa['boxes_3d'].tensor, dtype=np.float64)[:, :7]
            al = tuple(CLASSES[int(x)] for x in fa['labels_3d'])
            og = Detections(gl, tuple(f'ground:{t}:{i}' for i in range(len(gl))), gb, *gtr[t])
            oa = Detections(al, tuple(f'aerial:{t}:{i}' for i in range(len(al))), ab, *atr[t])
            kg = tr_g.update(og, time_us)
            ka = tr_a.update(oa, time_us)

            g_ids = [x[0] for x in ggt[t]]
            g_cls = tuple(x[1] for x in ggt[t])
            g_box = np.asarray([x[2] for x in ggt[t]], dtype=np.float64).reshape(-1, 7)
            a_ids = [x[0] for x in agt[t]]
            a_cls = tuple(x[1] for x in agt[t])
            a_box = np.asarray([x[2] for x in agt[t]], dtype=np.float64).reshape(-1, 7)
            g_link = side_links(og, g_cls, g_box, g_ids, cfg.eval_bev_iou)
            a_link = side_links(oa, a_cls, a_box, a_ids, cfg.eval_bev_iou)
            shared = set(g_ids) & set(a_ids)
            g_by = {gid: idx for idx, gid in enumerate(g_link) if gid is not None}
            a_by = {aid: idx for idx, aid in enumerate(a_link) if aid is not None}
            true_edges = {(g_by[i], a_by[i]) for i in shared if i in g_by and i in a_by}
            g_true_inst = {idx: gid for idx, gid in enumerate(g_link) if gid is not None}
            a_true_inst = {idx: aid for idx, aid in enumerate(a_link) if aid is not None}

            flist.append({
                'token': t, 'time_us': time_us,
                'g_centers': og.centers.copy(), 'a_centers': oa.centers.copy(),
                'g_classes': og.classes, 'a_classes': oa.classes,
                'g_keys': kg, 'a_keys': ka,
                'true_edges': true_edges, 'n_gt': len(shared), 'n_matchable': len(true_edges),
                'g_true_inst': g_true_inst, 'a_true_inst': a_true_inst,
            })
            s_gt += len(shared); s_match += len(true_edges); s_g += len(gl); s_a += len(al)
        frames_by_scene[sc_name] = flist
        tot_gt += s_gt; tot_matchable += s_match; tot_g += s_g; tot_a += s_a
        per_scene[sc_name] = {
            'n_frames': len(flist), 'n_gt': s_gt, 'n_matchable': s_match,
            'recall_ceiling_pct': round(s_match / s_gt * 100.0, 2) if s_gt else 0.0,
            'mean_g_dets': round(s_g / len(flist), 2), 'mean_a_dets': round(s_a / len(flist), 2),
        }

    n_frames = sum(len(v) for v in frames_by_scene.values())
    stats = {
        'dataset': 'Griffin-25m Official Unseen val (ZERO detector training overlap)',
        'n_scenes': len(frames_by_scene),
        'n_frames': n_frames,
        'total_shared_gt': tot_gt,
        'total_matchable_gt': tot_matchable,
        'recall_ceiling_pct': round(tot_matchable / tot_gt * 100.0, 2) if tot_gt else 0.0,
        'total_g_dets': tot_g, 'total_a_dets': tot_a,
        'mean_g_dets': round(tot_g / n_frames, 2), 'mean_a_dets': round(tot_a / n_frames, 2),
        'per_scene': per_scene,
    }
    return frames_by_scene, stats


# ---------- Suite 6.1: Recall Ceiling on Existing 7-scene Held-Out Split ----------
def compute_7scene_recall_ceiling() -> dict:
    cfg = Config()
    order, idx, (g_meta, a_meta), _ = load_inputs(ROOT, None)
    _, _, _, g_tr, g_gt, _ = g_meta
    _, _, _, a_tr, a_gt, _ = a_meta
    tot_gt = tot_match = tot_g = tot_a = 0
    per_scene = {}
    for sc, toks in order.items():
        s_gt = s_match = s_g = s_a = 0
        for t in toks:
            rec = idx[t]
            og = detections(rec, 'ground', g_tr[t])
            oa = detections(rec, 'aerial', a_tr[t])
            gl = reference_side(rec, 'ground', g_gt[t], g_tr[t], og, cfg)
            al = reference_side(rec, 'aerial', a_gt[t], a_tr[t], oa, cfg)
            shared = set(g_gt[t]) & set(a_gt[t])
            g_by = {gid: i for i, gid in enumerate(gl) if gid is not None}
            a_by = {aid: j for j, aid in enumerate(al) if aid is not None}
            te = {(g_by[i], a_by[i]) for i in shared if i in g_by and i in a_by}
            s_gt += len(shared); s_match += len(te); s_g += len(og.classes); s_a += len(oa.classes)
        tot_gt += s_gt; tot_match += s_match; tot_g += s_g; tot_a += s_a
        per_scene[sc] = {
            'n_frames': len(toks), 'n_gt': s_gt, 'n_matchable': s_match,
            'recall_ceiling_pct': round(s_match / s_gt * 100.0, 2) if s_gt else 0.0,
        }
    return {
        'n_scenes': len(order), 'n_frames': sum(len(v) for v in order.values()),
        'total_shared_gt': tot_gt, 'total_matchable_gt': tot_match,
        'recall_ceiling_pct': round(tot_match / tot_gt * 100.0, 2) if tot_gt else 0.0,
        'per_scene': per_scene,
    }


# ---------- Helpers for Full + Conditional Metrics ----------
def _metrics_full_and_cond(tp: int, fp: int, total_gt: int, total_matchable: int, elapsed_s: float, n_frames: int) -> dict:
    fn = total_gt - tp
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / total_gt if total_gt else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    cfn = max(0, total_matchable - tp)
    cr = tp / total_matchable if total_matchable else 0.0
    cf1 = 2 * tp / (2 * tp + fp + cfn) if (2 * tp + fp + cfn) else 0.0
    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'f1': round(f1, 6), 'precision': round(p, 6), 'recall': round(r, 6),
        'cond_f1': round(cf1, 6), 'cond_recall': round(cr, 6),
        'ms_per_frame': round(elapsed_s * 1000.0 / max(1, n_frames), 3),
    }


# ---------- Suite 6.2: Unseen Official val Ch 3 (10 Methods D0..D4 + 8-Arm Ablation) ----------
def run_ch3_unseen_val(frames_by_scene: dict) -> tuple[dict, dict]:
    all_frames = [fr for fl in frames_by_scene.values() for fr in fl]
    n_frames = len(all_frames)
    tot_gt = sum(fr['n_gt'] for fr in all_frames)
    tot_match = sum(fr['n_matchable'] for fr in all_frames)

    tiers = [
        ('D0_clean', 0.0, 0.0, 0.0),
        ('D1_drift_1.8m_6deg', 1.44, 1.08, 6.0),
        ('D2_drift_2.5m_10deg', 2.0, 1.5, 10.0),
        ('D2L_drift_3.6m_15deg', 2.88, 2.16, 15.0),
        ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0),
        ('D3_drift_6.5m_28deg', 5.2, 3.9, 28.0),
        ('D4_drift_8.0m_32deg', 6.4, 4.8, 32.0),
    ]
    methods = [
        'hungarian', 'sinkhorn_ot', 'spectral_gm', 'rrwm_gm', 'point_icp',
        'gnc_tls', 'mac_clique', 'ransac_2pt', 'ransac_2pt_safegate', 'rc_only',
    ]

    ch3_main = {}
    for tk, dx, dy, yaw in tiers:
        counts = {m: [0, 0] for m in methods}
        times = {m: 0.0 for m in methods}
        for fr in all_frames:
            g_xy = fr['g_centers'][:, :2]
            a_c = perturb_aerial_centers(fr['a_centers'], dx=dx, dy=dy, yaw_deg=yaw) if (dx or dy or yaw) else fr['a_centers']
            a_xy = a_c[:, :2]
            ng, na = len(g_xy), len(a_xy)
            legal = (np.asarray(fr['g_classes'])[:, None] == np.asarray(fr['a_classes'])[None, :]) if (ng and na) else np.zeros((ng, na), dtype=bool)
            te = fr['true_edges']
            for m in methods:
                t0 = time.perf_counter()
                if ng == 0 or na == 0:
                    ps = set()
                elif m == 'hungarian':
                    ps = set(fast_partial_assignment(g_xy, a_xy, legal, 4.0)[0])
                elif m == 'sinkhorn_ot':
                    ps = match_sinkhorn_ot(g_xy, a_xy, legal, 4.0)
                elif m == 'spectral_gm':
                    gc3 = fr['g_centers']
                    gd3 = {(i, k): float(np.linalg.norm(gc3[i] - gc3[k])) for i in range(len(gc3)) for k in range(i + 1, len(gc3))}
                    ad3 = {(j, l): float(np.linalg.norm(a_c[j] - a_c[l])) for j in range(len(a_c)) for l in range(j + 1, len(a_c))}
                    ps = set(match_spectral_gm(g_xy, a_xy, legal, gd3, ad3, reject_sum=4.0))
                elif m == 'rrwm_gm':
                    ps = set(match_rrwm_gm(g_xy, a_xy, legal, reject_sum=4.0))
                elif m == 'point_icp':
                    ps = set(match_point_icp(g_xy, a_xy, legal, reject_sum=4.0))
                elif m == 'gnc_tls':
                    ps = set(match_gnc_tls(g_xy, a_xy, legal, reject_sum=4.0))
                elif m == 'mac_clique':
                    ps = set(match_mac_clique(g_xy, a_xy, legal, reject_sum=4.0))
                elif m == 'ransac_2pt':
                    ps = set(match_ransac_2pt(g_xy, a_xy, legal, reject_sum=4.0))
                elif m == 'ransac_2pt_safegate':
                    ps = set(match_ransac_2pt_safegate(g_xy, a_xy, legal, reject_sum=4.0))
                elif m == 'rc_only':
                    a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
                    ps = set(fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, 4.0)[0])
                times[m] += time.perf_counter() - t0
                tp = len(ps & te)
                counts[m][0] += tp; counts[m][1] += len(ps - te)
        ch3_main[tk] = {
            m: _metrics_full_and_cond(counts[m][0], counts[m][1], tot_gt, tot_match, times[m], n_frames)
            for m in methods
        }
        r = ch3_main[tk]
        print(f"[UNSEEN-VAL CH3 {tk:22s}] Hung={r['hungarian']['f1']*100:5.2f}({r['hungarian']['cond_f1']*100:5.2f}) | "
              f"ICP={r['point_icp']['f1']*100:5.2f} | GNC={r['gnc_tls']['f1']*100:5.2f} | MAC={r['mac_clique']['f1']*100:5.2f} | "
              f"RAN={r['ransac_2pt']['f1']*100:5.2f} | RAN+G={r['ransac_2pt_safegate']['f1']*100:5.2f} | "
              f"RC={r['rc_only']['f1']*100:5.2f}({r['rc_only']['cond_f1']*100:5.2f}, {r['rc_only']['ms_per_frame']:.2f}ms)", flush=True)

    # 8-Arm Ablation on D0 & D2XL
    arms = [
        ('full_rc', dict()),
        ('wo_sc2_only', dict(use_sc2_clique=False)),
        ('wo_2pair_only', dict(use_2pair_seed=False)),
        ('wo_global_compat_both', dict(use_sc2_clique=False, use_2pair_seed=False)),
        ('wo_local_seed', dict(use_local_seed=False)),
        ('wo_2inlier_gate_only', dict(use_2inlier_gate=False)),
        ('wo_cauchy_irls', dict(use_irls=False)),
        ('wo_safe_gate', dict(use_safe_gate=False)),
    ]
    ch3_abl = {}
    for tk, dx, dy, yaw in [('D0_clean', 0.0, 0.0, 0.0), ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0)]:
        arm_res = {}
        for aname, kw in arms:
            tp = fp = 0
            t0 = time.perf_counter()
            for fr in all_frames:
                g_xy = fr['g_centers'][:, :2]
                a_c = perturb_aerial_centers(fr['a_centers'], dx=dx, dy=dy, yaw_deg=yaw) if (dx or dy or yaw) else fr['a_centers']
                a_xy = a_c[:, :2]
                ng, na = len(g_xy), len(a_xy)
                legal = (np.asarray(fr['g_classes'])[:, None] == np.asarray(fr['a_classes'])[None, :]) if (ng and na) else np.zeros((ng, na), dtype=bool)
                if ng and na:
                    a_cal, trig = rigid_consensus_disentangled(g_xy, a_xy, legal, reject_sum=4.0, **kw)
                    ps = set(fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, 4.0)[0])
                else:
                    ps = set()
                tp += len(ps & fr['true_edges']); fp += len(ps - fr['true_edges'])
            arm_res[aname] = _metrics_full_and_cond(tp, fp, tot_gt, tot_match, time.perf_counter() - t0, n_frames)
        base_f1 = arm_res['full_rc']['f1']
        base_cf1 = arm_res['full_rc']['cond_f1']
        for aname in arm_res:
            arm_res[aname]['delta_pp'] = round((arm_res[aname]['f1'] - base_f1) * 100.0, 3)
            arm_res[aname]['cond_delta_pp'] = round((arm_res[aname]['cond_f1'] - base_cf1) * 100.0, 3)
        ch3_abl[tk] = arm_res
        print(f"[UNSEEN-VAL ABL {tk}] " + ' | '.join(f"{k}={v['f1']*100:.2f}({v['delta_pp']:+.2f})" for k, v in arm_res.items()), flush=True)
    return ch3_main, ch3_abl


# ---------- Suite 6.3: Fair RANSAC-2Pt Multi-Seed & Budget Curve (with valid hypothesis count!) ----------
def ransac_2pt_instrumented(
    g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray,
    reject_sum: float = 4.0, n_iter: int = 200, seed: int = 2026,
    use_safe_gate: bool = False, search_gate: float = 25.0, tau_inlier: float = 1.80,
) -> tuple[set[tuple[int, int]], int]:
    """Bit-for-bit identical to match_ransac_2pt / match_ransac_2pt_safegate, plus valid hypothesis counter."""
    ng, na = len(g_xy), len(a_xy)
    if ng < 2 or na < 2:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return set(p), set(p), 0
    dist0 = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
    nodes = [(i, j) for i in range(ng) for j in range(na) if legal[i, j] and dist0[i, j] <= search_gate]
    if len(nodes) < 2:
        p, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        return set(p), set(p), 0
    g_d2 = np.linalg.norm(g_xy[:, None, :] - g_xy[None, :, :], axis=2)
    a_d2 = np.linalg.norm(a_xy[:, None, :] - a_xy[None, :, :], axis=2)
    rng = np.random.default_rng(seed)
    n_nodes = len(nodes)
    best_tf = a_xy
    p0, obj0 = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
    in0 = sum(1 for i, j in p0 if dist0[i, j] <= tau_inlier)
    best_score = (in0, round(obj0, 5))
    a_cent = a_xy.mean(axis=0)
    valid_hyps = 0
    for _ in range(n_iter):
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
        if float(np.linalg.norm((R @ a_cent + t) - a_cent)) > 18.0 or abs(math.degrees(th)) > 35.0:
            continue
        valid_hyps += 1
        a_tf = apply_rigid_2d(a_xy, R, t)
        d_tf = np.linalg.norm(g_xy[:, None, :] - a_tf[None, :, :], axis=2)
        masked = np.where(legal, d_tf, 1e9)
        n_in = int(np.sum(masked.min(axis=1) <= tau_inlier))
        if n_in >= max(2, best_score[0]):
            pairs, obj = fast_partial_assignment(g_xy, a_tf, legal, reject_sum)
            in_c = sum(1 for ii, jj in pairs if d_tf[ii, jj] <= tau_inlier)
            sc = (in_c, round(obj, 5))
            if sc > best_score:
                best_score = sc
                best_tf = a_tf
    pairs_f, _ = fast_partial_assignment(g_xy, best_tf, legal, reject_sum)
    pset_g, _ = _eval_safety_gate(g_xy, a_xy, best_tf, legal, reject_sum)
    return set(pairs_f), set(pset_g), valid_hyps


def run_ransac_budget_curve(frames_by_scene: dict, label: str, dx=4.0, dy=3.0, yaw=22.0) -> dict:
    all_frames = [fr for fl in frames_by_scene.values() for fr in fl]
    n_frames = len(all_frames)
    tot_gt = sum(fr['n_gt'] for fr in all_frames)
    tot_match = sum(fr.get('n_matchable', fr['n_gt']) for fr in all_frames)

    t0 = time.perf_counter()
    tp_rc = fp_rc = 0
    for fr in all_frames:
        g_xy = fr['g_centers'][:, :2]
        a_xy = perturb_aerial_centers(fr['a_centers'], dx=dx, dy=dy, yaw_deg=yaw)[:, :2]
        ng, na = len(g_xy), len(a_xy)
        legal = (np.asarray(fr['g_classes'])[:, None] == np.asarray(fr['a_classes'])[None, :]) if (ng and na) else np.zeros((ng, na), dtype=bool)
        if ng and na:
            a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
            ps = set(fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, 4.0)[0])
        else:
            ps = set()
        tp_rc += len(ps & fr['true_edges']); fp_rc += len(ps - fr['true_edges'])
    rc_ref = _metrics_full_and_cond(tp_rc, fp_rc, tot_gt, tot_match, time.perf_counter() - t0, n_frames)

    out = {'rc_only_ref': rc_ref, 'ransac_ungated': {}, 'ransac_safegate': {}}
    seeds = [2026, 2027, 2028, 2029, 2030]
    for iters in [200, 500, 1000, 2000]:
        u_f1s, u_cf1s, u_ps, u_rs = [], [], [], []
        g_f1s, g_cf1s, g_ps, g_rs = [], [], [], []
        mss, vhyps = [], []
        for sd in seeds:
            t0 = time.perf_counter()
            tp_u = fp_u = tp_g = fp_g = vh_sum = 0
            for fr in all_frames:
                g_xy = fr['g_centers'][:, :2]
                a_xy = perturb_aerial_centers(fr['a_centers'], dx=dx, dy=dy, yaw_deg=yaw)[:, :2]
                ng, na = len(g_xy), len(a_xy)
                legal = (np.asarray(fr['g_classes'])[:, None] == np.asarray(fr['a_classes'])[None, :]) if (ng and na) else np.zeros((ng, na), dtype=bool)
                ps_u, ps_g, vh = ransac_2pt_instrumented(g_xy, a_xy, legal, 4.0, n_iter=iters, seed=sd)
                te = fr['true_edges']
                tp_u += len(ps_u & te); fp_u += len(ps_u - te)
                tp_g += len(ps_g & te); fp_g += len(ps_g - te)
                vh_sum += vh
            el = time.perf_counter() - t0
            mu = _metrics_full_and_cond(tp_u, fp_u, tot_gt, tot_match, el, n_frames)
            mg = _metrics_full_and_cond(tp_g, fp_g, tot_gt, tot_match, el, n_frames)
            u_f1s.append(mu['f1']); u_cf1s.append(mu['cond_f1']); u_ps.append(mu['precision']); u_rs.append(mu['recall'])
            g_f1s.append(mg['f1']); g_cf1s.append(mg['cond_f1']); g_ps.append(mg['precision']); g_rs.append(mg['recall'])
            mss.append(mu['ms_per_frame']); vhyps.append(vh_sum / max(1, n_frames))
        out['ransac_ungated'][str(iters)] = {
            'n_iter': iters, 'n_seeds': len(seeds),
            'mean_f1': round(statistics.mean(u_f1s), 6), 'std_f1': round(statistics.stdev(u_f1s), 6),
            'mean_cond_f1': round(statistics.mean(u_cf1s), 6),
            'mean_precision': round(statistics.mean(u_ps), 6), 'mean_recall': round(statistics.mean(u_rs), 6),
            'mean_ms_per_frame': round(statistics.mean(mss), 3),
            'mean_valid_hyps_per_frame': round(statistics.mean(vhyps), 2),
        }
        out['ransac_safegate'][str(iters)] = {
            'n_iter': iters, 'n_seeds': len(seeds),
            'mean_f1': round(statistics.mean(g_f1s), 6), 'std_f1': round(statistics.stdev(g_f1s), 6),
            'mean_cond_f1': round(statistics.mean(g_cf1s), 6),
            'mean_precision': round(statistics.mean(g_ps), 6), 'mean_recall': round(statistics.mean(g_rs), 6),
            'mean_ms_per_frame': round(statistics.mean(mss), 3),
            'mean_valid_hyps_per_frame': round(statistics.mean(vhyps), 2),
        }
        u = out['ransac_ungated'][str(iters)]; g = out['ransac_safegate'][str(iters)]
        print(f"[RANSAC-CURVE {label} iters={iters:4d}] RC={rc_ref['f1']*100:5.2f}({rc_ref['ms_per_frame']:.2f}ms) | "
              f"Ungated={u['mean_f1']*100:5.2f}±{u['std_f1']*100:.2f}({u['mean_ms_per_frame']:.2f}ms, vh={u['mean_valid_hyps_per_frame']:.1f}) | "
              f"Gated={g['mean_f1']*100:5.2f}±{g['std_f1']*100:.2f}", flush=True)
    return out


# ---------- Suite 6.4: V2U4Real Permutation Test + Detector-Degradation Stress + Radius Sensitivity ----------
def run_v2u4real_audits(v2u_frames: dict) -> dict:
    all_frames = [fr for fl in v2u_frames.values() for fr in fl]
    n_frames = len(all_frames)
    tot_gt = sum(fr['n_gt'] for fr in all_frames)

    # 1) Dual-side independent random input-order permutation test (3 seeds) on D0 & D2XL
    perm_res = {}
    for tk, dx, dy, yaw in [('D0_clean', 0.0, 0.0, 0.0), ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0)]:
        seed_f1s = {}
        for sd in [0, 101, 102, 103]:  # 0 = original order, 101..103 = independent random shuffles
            rng = np.random.default_rng(sd) if sd else None
            tp = fp = 0
            for fr in all_frames:
                g_c = fr['g_centers']; a_c = fr['a_centers']
                a_c_p = perturb_aerial_centers(a_c, dx=dx, dy=dy, yaw_deg=yaw) if (dx or dy or yaw) else a_c
                ng, na = len(g_c), len(a_c_p)
                if ng == 0 or na == 0:
                    continue
                if sd == 0:
                    pg, pa = np.arange(ng), np.arange(na)
                else:
                    pg = rng.permutation(ng); pa = rng.permutation(na)
                inv_g = {int(orig): int(new) for new, orig in enumerate(pg)}
                inv_a = {int(orig): int(new) for new, orig in enumerate(pa)}
                te_p = {(inv_g[i], inv_a[j]) for i, j in fr['true_edges']}
                g_xy = g_c[pg, :2]; a_xy = a_c_p[pa, :2]
                g_cls = [fr['g_classes'][i] for i in pg]
                a_cls = [fr['a_classes'][j] for j in pa]
                legal = np.asarray(g_cls)[:, None] == np.asarray(a_cls)[None, :]
                a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
                ps = set(fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, 4.0)[0])
                tp += len(ps & te_p); fp += len(ps - te_p)
            f1 = 2 * tp / (2 * tp + fp + (tot_gt - tp))
            seed_f1s['orig' if sd == 0 else f'shuffle_{sd}'] = {'f1': round(f1, 6), 'tp': tp, 'fp': fp}
        shuf_vals = [v['f1'] for k, v in seed_f1s.items() if k != 'orig']
        perm_res[tk] = {
            'runs': seed_f1s,
            'max_abs_diff_pp': round(max(abs(v - seed_f1s['orig']['f1']) for v in shuf_vals) * 100.0, 4),
        }
        print(f"[V2U-PERM {tk}] orig={seed_f1s['orig']['f1']*100:.3f}% max_diff={perm_res[tk]['max_abs_diff_pp']:.4f} pp", flush=True)

    # 2) Simulated Detector-Degradation Stress on V2U4Real at D2XL (3 seeds)
    deg_configs = [
        ('Mild_miss15_noise0.25_fp10', 0.15, 0.25, 0.10),
        ('Severe_miss25_noise0.40_fp15', 0.25, 0.40, 0.15),
    ]
    deg_methods = ['hungarian', 'point_icp', 'gnc_tls', 'mac_clique', 'ransac_2pt', 'ransac_2pt_safegate', 'rc_only']
    deg_res = {}
    for dname, miss_p, xy_std, fp_rate in deg_configs:
        m_f1s = defaultdict(list); m_cf1s = defaultdict(list); m_ps = defaultdict(list); m_rs = defaultdict(list)
        ceilings = []
        for sd in [42, 43, 44]:
            rng = np.random.default_rng(sd)
            counts = {m: [0, 0] for m in deg_methods}
            tot_m = 0
            for fr in all_frames:
                g_c = fr['g_centers']; a_c = fr['a_centers']
                ng0, na0 = len(g_c), len(a_c)
                # Keep mask on both sides independently
                kg_idx = [i for i in range(ng0) if rng.random() >= miss_p]
                ka_idx = [j for j in range(na0) if rng.random() >= miss_p]
                g_map = {orig: new for new, orig in enumerate(kg_idx)}
                a_map = {orig: new for new, orig in enumerate(ka_idx)}
                te_s = {(g_map[i], a_map[j]) for i, j in fr['true_edges'] if i in g_map and j in a_map}
                tot_m += len(te_s)

                # Build noisy boxes + random FP clutter within scene bbox
                g_pts = g_c[kg_idx].copy() if kg_idx else np.zeros((0, 3), dtype=np.float64)
                a_pts = a_c[ka_idx].copy() if ka_idx else np.zeros((0, 3), dtype=np.float64)
                if len(g_pts):
                    g_pts[:, :2] += rng.normal(0.0, xy_std, size=(len(g_pts), 2))
                if len(a_pts):
                    a_pts[:, :2] += rng.normal(0.0, xy_std, size=(len(a_pts), 2))
                g_cls = [fr['g_classes'][i] for i in kg_idx]
                a_cls = [fr['a_classes'][j] for j in ka_idx]

                # Add FP clutter
                n_fp_g = int(rng.binomial(max(1, ng0), fp_rate))
                n_fp_a = int(rng.binomial(max(1, na0), fp_rate))
                if n_fp_g and len(g_c):
                    lo, hi = g_c[:, :2].min(axis=0) - 5.0, g_c[:, :2].max(axis=0) + 5.0
                    fp_xy = rng.uniform(lo, hi, size=(n_fp_g, 2))
                    g_pts = np.vstack([g_pts, np.hstack([fp_xy, np.zeros((n_fp_g, 1))])])
                    g_cls.extend(['car'] * n_fp_g)
                if n_fp_a and len(a_c):
                    lo, hi = a_c[:, :2].min(axis=0) - 5.0, a_c[:, :2].max(axis=0) + 5.0
                    fp_xy = rng.uniform(lo, hi, size=(n_fp_a, 2))
                    a_pts = np.vstack([a_pts, np.hstack([fp_xy, np.zeros((n_fp_a, 1))])])
                    a_cls.extend(['car'] * n_fp_a)

                # Apply D2XL drift to aerial
                a_pts_d = perturb_aerial_centers(a_pts, dx=4.0, dy=3.0, yaw_deg=22.0) if len(a_pts) else a_pts
                g_xy, a_xy = g_pts[:, :2], a_pts_d[:, :2]
                ng, na = len(g_xy), len(a_xy)
                legal = (np.asarray(g_cls)[:, None] == np.asarray(a_cls)[None, :]) if (ng and na) else np.zeros((ng, na), dtype=bool)
                for m in deg_methods:
                    if ng == 0 or na == 0:
                        ps = set()
                    elif m == 'hungarian':
                        ps = set(fast_partial_assignment(g_xy, a_xy, legal, 4.0)[0])
                    elif m == 'point_icp':
                        ps = set(match_point_icp(g_xy, a_xy, legal, reject_sum=4.0))
                    elif m == 'gnc_tls':
                        ps = set(match_gnc_tls(g_xy, a_xy, legal, reject_sum=4.0))
                    elif m == 'mac_clique':
                        ps = set(match_mac_clique(g_xy, a_xy, legal, reject_sum=4.0))
                    elif m == 'ransac_2pt':
                        ps = set(match_ransac_2pt(g_xy, a_xy, legal, reject_sum=4.0))
                    elif m == 'ransac_2pt_safegate':
                        ps = set(match_ransac_2pt_safegate(g_xy, a_xy, legal, reject_sum=4.0))
                    elif m == 'rc_only':
                        a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
                        ps = set(fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, 4.0)[0])
                    tp = len(ps & te_s)
                    counts[m][0] += tp; counts[m][1] += len(ps - te_s)
            ceilings.append(tot_m / tot_gt * 100.0)
            for m in deg_methods:
                mm = _metrics_full_and_cond(counts[m][0], counts[m][1], tot_gt, tot_m, 0.0, n_frames)
                m_f1s[m].append(mm['f1']); m_cf1s[m].append(mm['cond_f1'])
                m_ps[m].append(mm['precision']); m_rs[m].append(mm['recall'])
        deg_res[dname] = {
            'miss_prob': miss_p, 'xy_noise_std_m': xy_std, 'fp_rate': fp_rate,
            'mean_recall_ceiling_pct': round(statistics.mean(ceilings), 2),
            'methods': {
                m: {
                    'mean_f1': round(statistics.mean(m_f1s[m]), 6),
                    'std_f1': round(statistics.stdev(m_f1s[m]), 6),
                    'mean_cond_f1': round(statistics.mean(m_cf1s[m]), 6),
                    'mean_precision': round(statistics.mean(m_ps[m]), 6),
                    'mean_recall': round(statistics.mean(m_rs[m]), 6),
                } for m in deg_methods
            },
        }
        sm = deg_res[dname]['methods']
        print(f"[V2U-DEG {dname}] ceil={deg_res[dname]['mean_recall_ceiling_pct']:.1f}% | "
              f"Hung={sm['hungarian']['mean_f1']*100:5.2f} | ICP={sm['point_icp']['mean_f1']*100:5.2f} | "
              f"GNC={sm['gnc_tls']['mean_f1']*100:5.2f} | MAC={sm['mac_clique']['mean_f1']*100:5.2f} | "
              f"RAN+G={sm['ransac_2pt_safegate']['mean_f1']*100:5.2f} | "
              f"RC={sm['rc_only']['mean_f1']*100:5.2f}(cond={sm['rc_only']['mean_cond_f1']*100:5.2f})", flush=True)

    # 3) Reference Link Radius Sensitivity (r_gt = 1.5, 2.0, 2.5 m) at D0 & D2XL
    rad_res = {}
    rad_methods = ['hungarian', 'mac_clique', 'ransac_2pt_safegate', 'rc_only']
    # Precompute predictions once for D0 & D2XL
    preds_cache = {}
    for tk, dx, dy, yaw in [('D0_clean', 0.0, 0.0, 0.0), ('D2XL_drift_5.0m_22deg', 4.0, 3.0, 22.0)]:
        preds_cache[tk] = []
        for fr in all_frames:
            g_xy = fr['g_centers'][:, :2]
            a_xy = perturb_aerial_centers(fr['a_centers'], dx=dx, dy=dy, yaw_deg=yaw)[:, :2] if (dx or dy or yaw) else fr['a_centers'][:, :2]
            ng, na = len(g_xy), len(a_xy)
            legal = (np.asarray(fr['g_classes'])[:, None] == np.asarray(fr['a_classes'])[None, :]) if (ng and na) else np.zeros((ng, na), dtype=bool)
            d_p = {}
            for m in rad_methods:
                if ng == 0 or na == 0:
                    d_p[m] = set()
                elif m == 'hungarian':
                    d_p[m] = set(fast_partial_assignment(g_xy, a_xy, legal, 4.0)[0])
                elif m == 'mac_clique':
                    d_p[m] = set(match_mac_clique(g_xy, a_xy, legal, reject_sum=4.0))
                elif m == 'ransac_2pt_safegate':
                    d_p[m] = set(match_ransac_2pt_safegate(g_xy, a_xy, legal, reject_sum=4.0))
                elif m == 'rc_only':
                    a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
                    d_p[m] = set(fast_partial_assignment(g_xy, a_cal if trig else a_xy, legal, 4.0)[0])
            preds_cache[tk].append(d_p)

    for r_gt in [1.5, 2.0, 2.5]:
        # Build true_edges for radius r_gt
        te_list = []
        tot_r_gt = 0
        for fr in all_frames:
            g_xy, a_xy = fr['g_centers'][:, :2], fr['a_centers'][:, :2]
            ng, na = len(g_xy), len(a_xy)
            te = set()
            if ng and na:
                dm = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2)
                lg = np.asarray(fr['g_classes'])[:, None] == np.asarray(fr['a_classes'])[None, :]
                big = np.where(lg & (dm <= r_gt), dm, 1e6)
                ri, ci = linear_sum_assignment(big)
                for r, c in zip(ri, ci):
                    if big[r, c] <= r_gt:
                        te.add((int(r), int(c)))
            te_list.append(te); tot_r_gt += len(te)
        rad_res[f'r_{r_gt:.1f}m'] = {'total_links': tot_r_gt}
        for tk in ['D0_clean', 'D2XL_drift_5.0m_22deg']:
            rad_res[f'r_{r_gt:.1f}m'][tk] = {}
            for m in rad_methods:
                tp = sum(len(preds_cache[tk][k][m] & te_list[k]) for k in range(n_frames))
                fp = sum(len(preds_cache[tk][k][m] - te_list[k]) for k in range(n_frames))
                f1 = 2 * tp / (2 * tp + fp + (tot_r_gt - tp)) if tot_r_gt else 0.0
                rad_res[f'r_{r_gt:.1f}m'][tk][m] = round(f1, 6)
        print(f"[V2U-RADIUS r={r_gt:.1f}m links={tot_r_gt}] D2XL: Hung={rad_res[f'r_{r_gt:.1f}m']['D2XL_drift_5.0m_22deg']['hungarian']*100:.2f} | "
              f"MAC={rad_res[f'r_{r_gt:.1f}m']['D2XL_drift_5.0m_22deg']['mac_clique']*100:.2f} | "
              f"RAN+G={rad_res[f'r_{r_gt:.1f}m']['D2XL_drift_5.0m_22deg']['ransac_2pt_safegate']*100:.2f} | "
              f"RC={rad_res[f'r_{r_gt:.1f}m']['D2XL_drift_5.0m_22deg']['rc_only']*100:.2f}", flush=True)

    return {
        'permutation_invariance': perm_res,
        'simulated_detector_degradation_d2xl': deg_res,
        'reference_link_radius_sensitivity': rad_res,
    }


# ---------- Suite 6.5: Fixed Real-GT-ID CV-Switch-Proxy on Griffin-40m ----------
def run_g40m_fixed_real_gt_id_audit() -> dict:
    proto = json.loads((ROOT / 'data/MAVREC_DATASETS/protocols/griffin_40m_scene_disjoint_v1.json').read_text())
    test_scenes = set(proto['scenes']['test'])
    n40 = ROOT / 'datasets/griffin_50scenes_40m/griffin-nuscenes-full-retry-sceneinfos'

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

    vis_miss_g = {1: 0.45, 2: 0.25, 3: 0.12, 4: 0.05}
    vis_miss_a = {1: 0.50, 2: 0.30, 3: 0.16, 4: 0.08}
    vis_sig_g = {1: 0.55, 2: 0.40, 3: 0.30, 4: 0.25}
    vis_sig_a = {1: 0.75, 2: 0.55, 3: 0.42, 4: 0.35}

    cfg = Config()
    runs_r5 = []
    for det_seed, pert_seed in [(2026, 42), (2027, 43), (2028, 44)]:
        rng = np.random.default_rng(det_seed)
        adapted = {}
        for sc, toks in order.items():
            tr_g, tr_a = Tracker('g', cfg), Tracker('a', cfg)
            out_fl = []
            for tok in toks:
                ts = int(g_samps[tok]['timestamp'])
                ga_list, aa_list = g_anns[tok], d_anns[tok]
                shared_insts = {x['inst'] for x in ga_list} & {x['inst'] for x in aa_list}
                g_xy, g_cls, g_inst = [], [], []
                for x in ga_list:
                    if float(rng.random()) < vis_miss_g.get(x['vis'], 0.1):
                        continue
                    pt = x['xyz'][:2] + rng.normal(0.0, vis_sig_g.get(x['vis'], 0.3), size=2)
                    g_xy.append(pt); g_cls.append(x['cls']); g_inst.append(x['inst'])
                n_fp_g = int(rng.binomial(max(1, len(ga_list)), 0.08))
                if g_xy and n_fp_g > 0:
                    c0 = np.mean(g_xy, axis=0)
                    for _ in range(n_fp_g):
                        g_xy.append(c0 + rng.uniform(-35.0, 35.0, size=2)); g_cls.append('car'); g_inst.append(None)
                a_xyz, a_cls, a_inst = [], [], []
                for x in aa_list:
                    if float(rng.random()) < vis_miss_a.get(x['vis'], 0.15):
                        continue
                    pt = x['xyz'].copy(); pt[:2] += rng.normal(0.0, vis_sig_a.get(x['vis'], 0.45), size=2)
                    a_xyz.append(pt); a_cls.append(x['cls']); a_inst.append(x['inst'])
                n_fp_a = int(rng.binomial(max(1, len(aa_list)), 0.10))
                if a_xyz and n_fp_a > 0:
                    c0 = np.mean(a_xyz, axis=0)
                    for _ in range(n_fp_a):
                        pt = c0.copy(); pt[:2] += rng.uniform(-45.0, 45.0, size=2)
                        a_xyz.append(pt); a_cls.append('car'); a_inst.append(None)

                g_arr = np.asarray(g_xy, dtype=np.float64) if g_xy else np.zeros((0, 2), dtype=np.float64)
                a_arr = np.asarray(a_xyz, dtype=np.float64) if a_xyz else np.zeros((0, 3), dtype=np.float64)
                g_c3 = np.hstack([g_arr, np.zeros((len(g_arr), 1))]) if len(g_arr) else np.zeros((0, 3))
                kg = tr_g.update(SimpleObsWrapper(g_c3, tuple(g_cls)), ts)
                ka = tr_a.update(SimpleObsWrapper(a_arr, tuple(a_cls)), ts)

                g_true_inst = {i: inst for i, inst in enumerate(g_inst) if inst is not None}
                a_true_inst = {j: inst for j, inst in enumerate(a_inst) if inst is not None}
                g_by = {inst: i for i, inst in g_true_inst.items()}
                a_by = {inst: j for j, inst in a_true_inst.items()}
                te = {(g_by[inst], a_by[inst]) for inst in shared_insts if inst in g_by and inst in a_by}
                out_fl.append({
                    'token': tok, 'time_us': ts,
                    'g_centers': g_c3, 'a_centers': a_arr,
                    'g_classes': tuple(g_cls), 'a_classes': tuple(a_cls),
                    'g_keys': kg, 'a_keys': ka,
                    'true_edges': te, 'n_gt': len(shared_insts),
                    'g_true_inst': g_true_inst, 'a_true_inst': a_true_inst,
                })
            adapted[sc] = out_fl
        runs_r5.append(eval_same_frontend_stream(
            adapted, dx=2.0, dy=1.5, yaw_deg=10.0,
            jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=0.35, seed=pert_seed,
        ))
    summ = summarize_sf(runs_r5)
    print('[G40m FIXED REAL-ID R5 CV-Switch-Proxy]',
          {m: summ['summary'][m]['mean_cv_idsw'] for m in ['rc_only', 'rc_greedy', 'rc_ocsort', 'rc_bytetrack', 'rc_coalign_ema', 'budget_st_rc_1.0', 'budget_st_rc_plus_1.0']},
          flush=True)
    return summ


def main() -> None:
    t0 = time.perf_counter()
    print('=== SUITE 6.1: Recall Ceiling on Existing 7-Scene Held-Out & Official Unseen val ===', flush=True)
    ceil_7 = compute_7scene_recall_ceiling()
    print('7-Scene Held-Out Ceiling:', json.dumps(ceil_7, ensure_ascii=False), flush=True)

    val_frames, val_stats = load_griffin25m_official_val()
    print('Official Unseen val Stats:', json.dumps({k: v for k, v in val_stats.items() if k != 'per_scene'}, ensure_ascii=False), flush=True)

    print('\n=== SUITE 6.2: Official Unseen val Ch 3 (10 Methods D0..D4 + 8-Arm Ablation) ===', flush=True)
    val_ch3_main, val_ch3_abl = run_ch3_unseen_val(val_frames)

    print('\n=== SUITE 6.2b: Official Unseen val Ch 4 (10 Methods Same-Frontend RC+X + 10-Scene LOSO) ===', flush=True)
    regimes = [
        ('R0_clean', dict(), [42]),
        ('R1_drift_2.5_10', dict(dx=2.0, dy=1.5, yaw_deg=10.0), [42]),
        ('R2_drift_5.0_22', dict(dx=4.0, dy=3.0, yaw_deg=22.0), [42]),
        ('R3_jitter_1.5_6', dict(jitter_xy=1.5, jitter_yaw=6.0), [42, 43, 44]),
        ('R5_mixed_drift_jitter_idswap', dict(dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=1.0, jitter_yaw=4.0, idswap_prob=0.35), [42, 43, 44]),
        ('R6_abrupt_pose_switch', dict(abrupt_switch=True), [42]),
    ]
    val_ch4_sf = {}
    tot_match_val = val_stats['total_matchable_gt']
    for rn, kw, seeds in regimes:
        runs = [eval_same_frontend_stream(val_frames, seed=s, **kw) for s in seeds]
        s = summarize_sf(runs)
        # Also attach conditional F1 using total_matchable_gt
        for m in s['summary']:
            cf1s = []
            for r in runs:
                mm = r['methods'][m]
                tp, fp = mm['tp'], mm['fp']
                cf1s.append(2 * tp / (2 * tp + fp + max(0, tot_match_val - tp)) if tot_match_val else 0.0)
            s['summary'][m]['mean_cond_f1'] = round(statistics.mean(cf1s), 6)
        val_ch4_sf[rn] = s
        sm = s['summary']
        print(f"[UNSEEN-VAL CH4 {rn:28s}] RC={sm['rc_only']['mean_f1']*100:5.2f}(c={sm['rc_only']['mean_cond_f1']*100:5.2f}) | "
              f"RC+Grd={sm['rc_greedy']['mean_f1']*100:5.2f}(ov={sm['rc_greedy']['total_over_eta']}) | "
              f"RC+BT={sm['rc_bytetrack']['mean_f1']*100:5.2f}(ov={sm['rc_bytetrack']['total_over_eta']}) | "
              f"RC+CA={sm['rc_coalign_ema']['mean_f1']*100:5.2f}(ov={sm['rc_coalign_ema']['total_over_eta']}) | "
              f"ST={sm['budget_st_rc_1.0']['mean_f1']*100:5.2f}(ov={sm['budget_st_rc_1.0']['total_over_eta']}) | "
              f"ST+={sm['budget_st_rc_plus_1.0']['mean_f1']*100:5.2f}(c={sm['budget_st_rc_plus_1.0']['mean_cond_f1']*100:5.2f},ov={sm['budget_st_rc_plus_1.0']['total_over_eta']},assists={s['mean_pose_assists']})", flush=True)

    print('\n=== SUITE 6.3: Fair RANSAC Multi-Seed & High-Budget / Iso-Time Curves (D2XL) ===', flush=True)
    ransac_val = run_ransac_budget_curve(val_frames, 'Unseen-val')
    v2u_frames, _ = load_v2u4real_val()
    ransac_v2u = run_ransac_budget_curve(v2u_frames, 'V2U4Real')

    print('\n=== SUITE 6.4: V2U4Real Permutation + Detector Degradation + Link Radius Audits ===', flush=True)
    v2u_audits = run_v2u4real_audits(v2u_frames)

    print('\n=== SUITE 6.5: G40m Fixed Real-GT-ID CV-Switch-Proxy Audit ===', flush=True)
    g40_fixed = run_g40m_fixed_real_gt_id_audit()

    out = {
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'g25m_7scene_recall_ceiling': ceil_7,
        'g25m_official_unseen_val_stats': val_stats,
        'g25m_official_unseen_val_ch3_10methods': val_ch3_main,
        'g25m_official_unseen_val_ch3_8arm_ablation': val_ch3_abl,
        'g25m_official_unseen_val_ch4_same_frontend': val_ch4_sf,
        'ransac_multiseed_budget_curve_unseen_val_d2xl': ransac_val,
        'ransac_multiseed_budget_curve_v2u4real_d2xl': ransac_v2u,
        'v2u4real_integrity_and_degradation_audits': v2u_audits,
        'g40m_fixed_real_gt_id_r5_audit': g40_fixed,
    }
    out_p = Path('/tmp/rjy_work/v6_comprehensive_audit_suite.json')
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nDONE v6_comprehensive_audit_suite.json in {out["elapsed_s"]}s!', flush=True)


if __name__ == '__main__':
    main()
