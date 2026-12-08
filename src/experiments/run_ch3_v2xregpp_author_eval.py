#!/usr/bin/env python3
"""Fair, reproducible evaluation of official MassimoQu/v2i-calib (V2X-Reg++) box-level module
alongside Hungarian, RANSAC-2Pt, RC-Only (ours), and VFM-RC (ours) on:
  1. Griffin-25m Held-Out 7 scenes (1,043 frames)
  2. Griffin-25m Official Unseen Val 10 scenes (1,490 frames)

Reports raw TP/FP/FN/FN_co, Precision, Recall, Overall F1, Conditional F1,
known-drift Translation Error (TE, m) & Rotation Error (RE, deg), and CPU runtime (ms/frame).
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
import types

import numpy as np

# Minimal shims ONLY because v2i-calib's legacy/reader/__init__.py eagerly imports
# unused DAIR-V2X/V2X-Sim readers. Zero edits to any v2i-calib algorithm file!
_ed = types.ModuleType('easydict')
class EasyDict(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)
    def __setattr__(self, k, v):
        self[k] = v
_ed.EasyDict = EasyDict
sys.modules['easydict'] = _ed
_pq = types.ModuleType('pyquaternion')
_pq.Quaternion = object
sys.modules['pyquaternion'] = _pq

ROOT = Path('/root/rjy')
for p in (
    str(ROOT),
    '/tmp/rjy_work',
    str(ROOT / 'vfm_exp'),
    str(ROOT / 'third_party/v2i_calib_official'),
    str(ROOT / 'third_party/v2i_calib_official/legacy'),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from scipy.spatial.transform import Rotation  # noqa: E402
from experiments_real.ch4_budget_history.run_experiment import (  # noqa: E402
    Config,
    Detections,
    SIDES,
    detections,
    evaluation_edges,
    load_inputs,
    reference_side,
    side_links,
)
from run_v6_comprehensive_audit_suite import CLASSES, _load_pkl  # noqa: E402
from run_vfm_multitask_experiments import (  # noqa: E402
    apply_drift_xy,
    apply_rigid_2d,
    fast_partial_assignment,
    fit_rigid_2d,
    load_vfm_cache,
    match_vfm_rc_re_plus,
    rigid_consensus_calibrate,
)
from calib.config import MatchingConfig, SolverConfig  # noqa: E402
from calib.matching.engine import MatchingEngine  # noqa: E402
from calib.solvers.svd import ExtrinsicSolver  # noqa: E402
from v2x_calib.reader.BBox3d import BBox3d  # noqa: E402
from v2x_calib.utils import convert_6DOF_to_T, implement_T_points_n_3  # noqa: E402

DRIFTS = {
    'D0': (0.0, 0.0, 0.0),
    'D2': (2.0, 1.5, 10.0),       # 2.5 m / 10 deg
    'D2XL': (4.0, 3.0, 22.0),     # 5.0 m / 22 deg
    'D4': (6.4, 4.8, 32.0),       # 8.0 m / 32 deg
}


def load_heldout7_with_boxes() -> list[dict]:
    cfg = Config()
    order_ho, recs_ho, meta_ho, _ = load_inputs(ROOT, None)
    frames = []
    for sc in sorted(order_ho):
        for t in order_ho[sc]:
            rec = recs_ho[t]
            tfs = [side[3][t] for side in meta_ho]
            og = detections(rec, 'ground', tfs[0])
            oa = detections(rec, 'aerial', tfs[1])
            gt = [side[4].get(t, {}) for side in meta_ho]
            links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, [og, oa])]
            shared = set(gt[0]) & set(gt[1])
            true_edges = evaluation_edges(*links, shared)
            g_scores = [float(x.get('score', 1.0)) for x in rec['ground']['targets']]
            a_scores = [float(x.get('score', 1.0)) for x in rec['aerial']['targets']]
            frames.append({
                'token': t,
                'scene': sc,
                'og': og,
                'oa': oa,
                'g_centers': og.centers.copy(),
                'a_centers': oa.centers.copy(),
                'g_classes': og.classes,
                'a_classes': oa.classes,
                'g_scores': g_scores,
                'a_scores': a_scores,
                'true_edges': true_edges,
                'n_gt': len(shared),
                'n_matchable': len(true_edges),
            })
    return frames


def load_val10_with_boxes() -> list[dict]:
    data_dir = ROOT / 'datasets/griffin_50scenes_25m/griffin-nuscenes'
    split = json.loads((
        ROOT / 'runs/TopologyRelations/PersonTopology_MAVREC/official_repro/repos/'
        'Griffin_official_api_snapshot/data/split_datas/griffin_50scenes_25m.json'
    ).read_text(encoding='utf-8'))['batch_split']
    pkl_dir = ROOT / 'runs/griffin_50scenes_25m_reproduction_20260711/upload_griffin_50scenes_25m/pkls'
    v_map = {r['token']: r for r in _load_pkl(pkl_dir / 'results_vehicle_single.pkl')}
    d_map = {r['token']: r for r in _load_pkl(pkl_dir / 'results_drone_side_single.pkl')}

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
    cfg = Config()
    frames = []
    for sc_tok, sc_info in sorted(gsc.items(), key=lambda kv: kv[1]['name']):
        sc_name = sc_info['name']
        sc_tokens = sorted([t for t in gtoks if gs[t]['scene_token'] == sc_tok], key=lambda t: gs[t]['timestamp'])
        for t in sc_tokens:
            fg, fa = v_map[t], d_map[t]
            gb = np.asarray(fg['boxes_3d'].tensor, dtype=np.float64)[:, :7]
            gl = tuple(CLASSES[int(x)] for x in fg['labels_3d'])
            g_scores = [float(x) for x in fg.get('scores_3d', np.ones(len(gl)))]
            ab = np.asarray(fa['boxes_3d'].tensor, dtype=np.float64)[:, :7]
            al = tuple(CLASSES[int(x)] for x in fa['labels_3d'])
            a_scores = [float(x) for x in fa.get('scores_3d', np.ones(len(al)))]
            og = Detections(gl, tuple(f'ground:{t}:{i}' for i in range(len(gl))), gb, *gtr[t])
            oa = Detections(al, tuple(f'aerial:{t}:{i}' for i in range(len(al))), ab, *atr[t])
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
            frames.append({
                'token': t,
                'scene': sc_name,
                'og': og,
                'oa': oa,
                'g_centers': og.centers.copy(),
                'a_centers': oa.centers.copy(),
                'g_classes': og.classes,
                'a_classes': oa.classes,
                'g_scores': g_scores,
                'a_scores': a_scores,
                'true_edges': true_edges,
                'n_gt': len(shared),
                'n_matchable': len(true_edges),
            })
    return frames


def make_world_bboxes(obs: Detections, scores: list[float], drift: tuple[float, float, float] | None, flatten_z: bool) -> list[BBox3d]:
    out = []
    if len(obs.centers) == 0:
        return out
    ctr_xy = np.mean(obs.centers[:, :2], axis=0)
    if drift is not None and any(x != 0.0 for x in drift):
        dx, dy, yaw_deg = drift
        th = math.radians(yaw_deg)
        c, s = math.cos(th), math.sin(th)
        Rm = np.array([[c, -s], [s, c]], dtype=np.float64)
        do_drift = True
    else:
        do_drift = False
    for i in range(len(obs.centers)):
        cx, cy, cz = obs.centers[i]
        h = float(obs.boxes[i, 5])
        if flatten_z:
            cz = 0.5 * h
        bot_xy = obs.footprints[i] + np.array([cx, cy])
        if do_drift:
            bot_xy = (bot_xy - ctr_xy) @ Rm.T + ctr_xy + np.array([dx, dy])
        bot = np.column_stack([bot_xy, np.full(4, cz - 0.5 * h)])
        top = np.column_stack([bot_xy, np.full(4, cz + 0.5 * h)])
        c8 = np.vstack([bot, top]).astype(np.float64)
        out.append(BBox3d(bbox_type=obs.classes[i], bbox_8_3=c8, confidence=float(scores[i])))
    return out


def ransac_2pt_calibrate(g_xy: np.ndarray, a_xy: np.ndarray, legal: np.ndarray, n_iter: int = 200, seed: int = 42):
    ng, na = len(g_xy), len(a_xy)
    if ng < 2 or na < 2:
        return np.eye(2), np.zeros(2), False
    pairs = np.argwhere(legal)
    if len(pairs) < 2:
        return np.eye(2), np.zeros(2), False
    rng = np.random.default_rng(seed)
    best_R, best_t = np.eye(2), np.zeros(2)
    best_in, best_j = 0, -1e9
    n_p = len(pairs)
    for _ in range(n_iter):
        idx = rng.choice(n_p, size=2, replace=False)
        (g1, a1), (g2, a2) = pairs[idx[0]], pairs[idx[1]]
        if g1 == g2 or a1 == a2:
            continue
        dg = math.hypot(g_xy[g1, 0] - g_xy[g2, 0], g_xy[g1, 1] - g_xy[g2, 1])
        da = math.hypot(a_xy[a1, 0] - a_xy[a2, 0], a_xy[a1, 1] - a_xy[a2, 1])
        if dg < 1.5 or abs(dg - da) > 1.8:
            continue
        R, t, _ = fit_rigid_2d(a_xy[[a1, a2]], g_xy[[g1, g2]])
        if math.hypot(t[0], t[1]) > 150.0:
            pass
        a_cal = apply_rigid_2d(a_xy, R, t)
        edges, score = fast_partial_assignment(g_xy, a_cal, legal, 4.0)
        n_in = len(edges)
        if (n_in, score) > (best_in, best_j):
            best_in, best_j, best_R, best_t = n_in, score, R, t
    if best_in >= 2:
        a_cal = apply_rigid_2d(a_xy, best_R, best_t)
        edges, _ = fast_partial_assignment(g_xy, a_cal, legal, 4.0)
        if len(edges) >= 2:
            gs = np.array([g_xy[i] for i, _ in edges])
            as_ = np.array([a_xy[j] for _, j in edges])
            R_ref, t_ref, _ = fit_rigid_2d(as_, gs)
            return R_ref, t_ref, True
    return np.eye(2), np.zeros(2), False


def pose_errors_2d(R_est: np.ndarray, t_est: np.ndarray, a_clean_xy: np.ndarray, a_drifted_xy: np.ndarray, yaw_deg: float) -> tuple[float, float]:
    """Compute scene-center XY translation residual TE (m) and yaw rotation error RE (deg)."""
    if len(a_clean_xy) == 0:
        return 0.0, 0.0
    a_cal = apply_rigid_2d(a_drifted_xy, R_est, t_est)
    # Scene-centroid translation error (origin-invariant!)
    te_m = float(np.linalg.norm(np.mean(a_cal, axis=0) - np.mean(a_clean_xy, axis=0)))
    yaw_est = math.degrees(math.atan2(R_est[1, 0], R_est[0, 0]))
    re_deg = abs((yaw_est - (-yaw_deg) + 180.0) % 360.0 - 180.0)
    return te_m, re_deg


def summarize_counts(tp: int, fp: int, n_gt: int, n_matchable: int, tes: list[float], res: list[float], n_cal: int, n_frames: int, ms_per_frame: float) -> dict:
    fn = n_gt - tp
    fn_co = n_matchable - tp
    prec = (100.0 * tp / (tp + fp)) if (tp + fp) else 0.0
    rec = (100.0 * tp / n_gt) if n_gt else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    rec_co = (100.0 * tp / n_matchable) if n_matchable else 0.0
    cond_f1 = (2.0 * prec * rec_co / (prec + rec_co)) if (prec + rec_co) else 0.0
    out = {
        'tp': tp, 'fp': fp, 'fn': fn, 'fn_co': fn_co,
        'n_gt': n_gt, 'n_matchable': n_matchable,
        'precision': round(prec, 2), 'recall': round(rec, 2),
        'f1': round(f1, 2), 'cond_f1': round(cond_f1, 2),
        'cal_rate_pct': round(100.0 * n_cal / n_frames, 2) if n_frames else 0.0,
        'ms_per_frame': round(ms_per_frame, 2),
    }
    if tes:
        arr_t = np.asarray(tes, dtype=np.float64)
        arr_r = np.asarray(res, dtype=np.float64)
        succ = np.mean((arr_t <= 1.0) & (arr_r <= 2.0)) * 100.0
        out.update({
            'te_median_m': round(float(np.median(arr_t)), 3),
            'te_mean_m': round(float(np.mean(arr_t)), 3),
            're_median_deg': round(float(np.median(arr_r)), 2),
            're_mean_deg': round(float(np.mean(arr_r)), 2),
            'pose_succ_1m_2deg_pct': round(float(succ), 2),
        })
    return out


def eval_split(name: str, frames: list[dict], vfm_map: dict) -> dict:
    # Build two official V2X-Reg++ box-level author module configs
    m_raw = MatchingConfig(
        strategy=['category', 'core'],
        core_components=['centerpoint_distance', 'vertex_distance'],
        filter_strategy='thresholdRetained',
        filter_threshold=4,
        matches2extrinsic='weightedSVD',
        svd_strategy='svd_with_match',
        distance_thresholds={'car': 1.5, 'truck': 2.0, 'bus': 2.0, 'van': 1.5, 'pedestrian': 1.0, 'cyclist': 1.0, 'detected': 1.5},
        prior_weight=0.0, parallel_flag=False, corresponding_parallel=False,
    )
    eng_raw = MatchingEngine(m_raw)
    sol_raw = ExtrinsicSolver(m_raw, SolverConfig(stability_gate=3, max_iterations=1))

    m_flat = MatchingConfig(
        strategy=['category', 'core'],
        core_components=['centerpoint_distance', 'vertex_distance'],
        filter_strategy='thresholdRetained',
        filter_threshold=2,
        matches2extrinsic='weightedSVD',
        svd_strategy='svd_with_match',
        distance_thresholds={'car': 2.0, 'truck': 2.5, 'bus': 2.5, 'van': 2.0, 'pedestrian': 1.0, 'cyclist': 1.0, 'detected': 2.0},
        prior_weight=0.0, parallel_flag=False, corresponding_parallel=False,
    )
    eng_flat = MatchingEngine(m_flat)
    sol_flat = ExtrinsicSolver(m_flat, SolverConfig(stability_gate=3, max_iterations=1))

    out = {'n_frames': len(frames), 'n_gt': sum(f['n_gt'] for f in frames), 'n_matchable': sum(f['n_matchable'] for f in frames), 'drifts': {}}

    for dname, drift in DRIFTS.items():
        dx, dy, yaw_deg = drift
        out['drifts'][dname] = {}
        methods = ['Hungarian', 'RANSAC-2Pt', 'V2X-Reg++_Author_Raw3D', 'V2X-Reg++_Author_FlatZ', 'RC-Only', 'VFM-RC']
        acc = {m: {'tp': 0, 'fp': 0, 'tes': [], 'res': [], 'n_cal': 0, 't_sec': 0.0} for m in methods}
        n_gt_tot = out['n_gt']
        n_m_tot = out['n_matchable']
        n_fr = len(frames)

        for fi, fr in enumerate(frames):
            g_xy = fr['g_centers'][:, :2]
            a_clean = fr['a_centers'][:, :2]
            a_xy = apply_drift_xy(a_clean, dx, dy, yaw_deg)
            ng, na = len(g_xy), len(a_xy)
            legal = np.zeros((ng, na), dtype=bool)
            for i in range(ng):
                for j in range(na):
                    if fr['g_classes'][i] == fr['a_classes'][j]:
                        legal[i, j] = True
            te_set = fr['true_edges']

            # 1. Hungarian
            t0 = time.perf_counter()
            e_h, _ = fast_partial_assignment(g_xy, a_xy, legal, 4.0)
            acc['Hungarian']['t_sec'] += time.perf_counter() - t0
            e_h_set = set(e_h)
            tp = len(e_h_set & te_set); acc['Hungarian']['tp'] += tp; acc['Hungarian']['fp'] += len(e_h_set) - tp

            # 2. RANSAC-2Pt
            t0 = time.perf_counter()
            R_r, t_r, ok_r = ransac_2pt_calibrate(g_xy, a_xy, legal, n_iter=200, seed=42 + fi)
            a_cal_r = apply_rigid_2d(a_xy, R_r, t_r) if ok_r else a_xy
            e_r, _ = fast_partial_assignment(g_xy, a_cal_r, legal, 4.0)
            acc['RANSAC-2Pt']['t_sec'] += time.perf_counter() - t0
            e_r_set = set(e_r)
            tp = len(e_r_set & te_set); acc['RANSAC-2Pt']['tp'] += tp; acc['RANSAC-2Pt']['fp'] += len(e_r_set) - tp
            if ok_r:
                acc['RANSAC-2Pt']['n_cal'] += 1
            if na > 0:
                te_m, re_d = pose_errors_2d(R_r if ok_r else np.eye(2), t_r if ok_r else np.zeros(2), a_clean, a_xy, yaw_deg)
                acc['RANSAC-2Pt']['tes'].append(te_m); acc['RANSAC-2Pt']['res'].append(re_d)

            # 3 & 4. Official V2X-Reg++ box-level author modules (Raw3D & FlatZ)
            T_dummy = np.eye(4)
            for mkey, eng, sol, fz in [
                ('V2X-Reg++_Author_Raw3D', eng_raw, sol_raw, False),
                ('V2X-Reg++_Author_FlatZ', eng_flat, sol_flat, True),
            ]:
                t0 = time.perf_counter()
                g_boxes = make_world_bboxes(fr['og'], fr['g_scores'], None, fz)
                a_boxes = make_world_bboxes(fr['oa'], fr['a_scores'], drift, fz)
                ok_v = False
                R_v, t_v = np.eye(2), np.zeros(2)
                if g_boxes and a_boxes:
                    ms, _ = eng.compute(a_boxes, g_boxes, T_hint=None, T_eval=None)
                    if ms:
                        T6, _, _ = sol.solve(a_boxes, g_boxes, ms, T_dummy)
                        T_est = convert_6DOF_to_T(T6)
                        if np.all(np.isfinite(T_est)):
                            R_v = T_est[:2, :2]
                            yaw_v = math.atan2(R_v[1, 0], R_v[0, 0])
                            R_v = np.array([[math.cos(yaw_v), -math.sin(yaw_v)], [math.sin(yaw_v), math.cos(yaw_v)]])
                            a_xyz_drifted = np.array([b.get_bbox3d_8_3().mean(axis=0) for b in a_boxes])
                            a_cal_v = implement_T_points_n_3(T_est, a_xyz_drifted)[:, :2]
                            t_v = np.mean(a_cal_v, axis=0) - R_v @ np.mean(a_xy, axis=0)
                            ok_v = True
                if not ok_v:
                    a_cal_v = a_xy
                e_v, _ = fast_partial_assignment(g_xy, a_cal_v, legal, 4.0)
                acc[mkey]['t_sec'] += time.perf_counter() - t0
                e_v_set = set(e_v)
                tp = len(e_v_set & te_set); acc[mkey]['tp'] += tp; acc[mkey]['fp'] += len(e_v_set) - tp
                if ok_v:
                    acc[mkey]['n_cal'] += 1
                if na > 0:
                    te_m = float(np.linalg.norm(np.mean(a_cal_v, axis=0) - np.mean(a_clean, axis=0)))
                    yaw_est = math.degrees(math.atan2(R_v[1, 0], R_v[0, 0])) if ok_v else 0.0
                    re_d = abs((yaw_est - (-yaw_deg) + 180.0) % 360.0 - 180.0)
                    acc[mkey]['tes'].append(te_m); acc[mkey]['res'].append(re_d)

            # 5. RC-Only (Ours pure spatial)
            t0 = time.perf_counter()
            g_dists = {(i, k): float(math.hypot(g_xy[i, 0] - g_xy[k, 0], g_xy[i, 1] - g_xy[k, 1])) for i in range(ng) for k in range(i + 1, ng)}
            a_dists = {(j, l): float(math.hypot(a_xy[j, 0] - a_xy[l, 0], a_xy[j, 1] - a_xy[l, 1])) for j in range(na) for l in range(j + 1, na)}
            a_cal_rc, ok_rc, info_rc = rigid_consensus_calibrate(g_xy, a_xy, legal, g_dists, a_dists)
            e_rc, _ = fast_partial_assignment(g_xy, a_cal_rc, legal, 4.0)
            acc['RC-Only']['t_sec'] += time.perf_counter() - t0
            e_rc_set = set(e_rc)
            tp = len(e_rc_set & te_set); acc['RC-Only']['tp'] += tp; acc['RC-Only']['fp'] += len(e_rc_set) - tp
            if ok_rc:
                acc['RC-Only']['n_cal'] += 1
            if na > 0:
                te_m = float(np.linalg.norm(np.mean(a_cal_rc, axis=0) - np.mean(a_clean, axis=0)))
                yaw_est = float(info_rc.get('yaw_deg', 0.0)) if ok_rc else 0.0
                re_d = abs((yaw_est - (-yaw_deg) + 180.0) % 360.0 - 180.0)
                acc['RC-Only']['tes'].append(te_m); acc['RC-Only']['res'].append(re_d)

            # 6. VFM-RC (Ours spatial + appearance)
            t0 = time.perf_counter()
            vfm_entry = vfm_map.get(fr['token'])
            e_vfm, a_cal_vfm, ok_vfm, _ = match_vfm_rc_re_plus(g_xy, a_xy, legal, vfm_entry)
            acc['VFM-RC']['t_sec'] += time.perf_counter() - t0
            e_vfm_set = set(e_vfm)
            tp = len(e_vfm_set & te_set); acc['VFM-RC']['tp'] += tp; acc['VFM-RC']['fp'] += len(e_vfm_set) - tp
            if ok_vfm:
                acc['VFM-RC']['n_cal'] += 1

        print(f'\n=== {name} | {dname} ({dx},{dy},{yaw_deg}deg) ===', flush=True)
        for m in methods:
            st = acc[m]
            summary = summarize_counts(
                st['tp'], st['fp'], n_gt_tot, n_m_tot,
                st['tes'], st['res'], st['n_cal'], n_fr,
                1000.0 * st['t_sec'] / n_fr,
            )
            out['drifts'][dname][m] = summary
            te_s = f"TE={summary.get('te_median_m', '-'):>5}m RE={summary.get('re_median_deg', '-'):>5}deg succ={summary.get('pose_succ_1m_2deg_pct', '-'):>5}%" if 'te_median_m' in summary else ''
            print(f"  {m:24s} | P={summary['precision']:5.2f} R={summary['recall']:5.2f} F1={summary['f1']:5.2f} cF1={summary['cond_f1']:5.2f} | cal={summary['cal_rate_pct']:5.1f}% | {summary['ms_per_frame']:5.2f}ms/fr | {te_s}", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    print('Loading Griffin-25m Held-Out 7 & Official Val 10 with full 3D boxes...', flush=True)
    ho7 = load_heldout7_with_boxes()
    vfm_ho = load_vfm_cache('heldout7')
    val10 = load_val10_with_boxes()
    vfm_val = load_vfm_cache('unseen_val10')
    print(f'Loaded HO7={len(ho7)} frames, Val10={len(val10)} frames in {time.time()-t0:.1f}s', flush=True)

    res = {
        'protocol': {
            'v2xregpp_repo': 'https://github.com/MassimoQu/v2i-calib (unmodified calib/ + legacy/v2x_calib/)',
            'final_pairing_rule': 'identical fast_partial_assignment (same-class, 4.0m bilateral rejection gate)',
            'timing_scope': 'single-thread CPU calibration + final pairing only (excludes 3D detection and offline VFM extraction)',
            'pose_error_definition': 'TE = ||mean(calibrated_aerial_xy) - mean(clean_aerial_xy)||_2; RE = |yaw_est - (-yaw_drift)| mod 360',
        },
        'griffin25m_ho7': eval_split('Griffin-25m Held-Out 7', ho7, vfm_ho),
        'griffin25m_val10': eval_split('Griffin-25m Official Val 10', val10, vfm_val),
    }
    out_path = ROOT / 'vfm_exp/ch3_v2xregpp_author_results.json'
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nSAVED: {out_path} ({time.time()-t0:.1f}s total)', flush=True)


if __name__ == '__main__':
    main()
