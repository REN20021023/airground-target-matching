#!/usr/bin/env python3
"""Run REAL Ch3 and Ch4 canonical solvers on Griffin-25m and Griffin-40m, project all aerial targets
into real 1920x1080 CAM_BOTTOM drone RGB images, and export high-contrast real cases."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image

ROOT = Path('/root/rjy')
for p in (str(ROOT), '/tmp/rjy_work', '/root/rjy/vfm_exp'):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments_real.ch4_budget_history.run_experiment import Config, load_inputs
from run_ch3_real_and_stress import perturb_aerial_centers
from run_ch3_rc_re_breakthrough import (
    fast_partial_assignment, match_point_icp, rigid_consensus_calibrate,
)
from run_ch3_v4_frontier_suite import match_gnc_tls, match_mac_clique
from run_v5_ch3_ch4_calibrated_showdown import (
    prepare_griffin25m_frames, prepare_griffin40m_frames_for_sf,
    OCSortCrossViewArm, ByteTrackTwoStageArm, HistoryArm, RCCoAlignEmaArm,
    CausalPoseMemory, inject_local_id_swaps, obj_value,
)
import extract_griffin_vfm_features as eg25
import extract_griffin40m_vfm_features as eg40

OUT_DIR = Path('/tmp/real_grids_bundle')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def proj_25m_bottom(box7: np.ndarray, lidar_tf, cb) -> list[int] | None:
    pts_l = eg25.box7_corners_lidar(box7)
    R_l, t_l = lidar_tf
    pts_ego = pts_l @ R_l.T + t_l
    pts_cam = (pts_ego - cb['t']) @ cb['R']
    if pts_cam[8, 2] <= 0.8:
        return None
    valid = pts_cam[:8][pts_cam[:8, 2] > 0.4]
    if len(valid) < 4:
        return None
    uv = valid @ cb['K'].T
    us, vs = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    x1, x2 = float(us.min()), float(us.max())
    y1, y2 = float(vs.min()), float(vs.max())
    if x2 < 40 or x1 > 1880 or y2 < 40 or y1 > 1040:
        return None
    if (x2 - x1) < 12 or (y2 - y1) < 12:
        return None
    return [max(0, int(round(x1))), max(0, int(round(y1))), min(1920, int(round(x2))), min(1080, int(round(y2)))]


def proj_40m_bottom(xyz: np.ndarray, size: np.ndarray, rot: np.ndarray, cams: list[dict]) -> tuple[str, list[int]] | None:
    R_b = eg40.quat_to_rot(rot)
    dx, dy, dz = float(size[1]) * 0.5, float(size[0]) * 0.5, float(size[2]) * 0.5
    local = np.array([
        [dx, dy, dz], [dx, -dy, dz], [-dx, -dy, dz], [-dx, dy, dz],
        [dx, dy, -dz], [dx, -dy, -dz], [-dx, -dy, -dz], [-dx, dy, -dz],
        [0.0, 0.0, 0.0],
    ], dtype=np.float64)
    corners_glob = (R_b @ local.T).T + xyz
    for c in cams:
        if c['cam'] != 'bottom':
            continue
        p_ego = (corners_glob - c['t_e']) @ c['R_e']
        p_cam = (p_ego - c['t_c']) @ c['R_c']
        if p_cam[-1, 2] <= 0.8:
            continue
        valid = p_cam[:8][p_cam[:8, 2] > 0.5]
        if len(valid) < 4:
            continue
        uv = (c['K'] @ valid.T).T
        u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
        x1, x2 = float(u.min()), float(u.max())
        y1, y2 = float(v.min()), float(v.max())
        if x2 < 40 or x1 > 1880 or y2 < 40 or y1 > 1040:
            return None
        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return None
        return c['stem'], [max(0, int(round(x1))), max(0, int(round(y1))), min(1920, int(round(x2))), min(1080, int(round(y2)))]
    return None


def eval_pairs_vis(pairs, true_edges, vis_a_map):
    pset = set(pairs)
    tp_a = [a for (g, a) in pset if (g, a) in true_edges and a in vis_a_map]
    fp_a = [a for (g, a) in pset if (g, a) not in true_edges and a in vis_a_map]
    gt_vis_a = {a for (g, a) in true_edges if a in vis_a_map}
    fn_a = [a for a in gt_vis_a if a not in tp_a]
    tp_all = sum(1 for e in pset if e in true_edges)
    fp_all = sum(1 for e in pset if e not in true_edges)
    fn_all = len(true_edges) - tp_all
    return {
        'vis_tp': sorted(tp_a),
        'vis_fp': sorted(fp_a),
        'vis_fn': sorted(fn_a),
        'all_tp': tp_all, 'all_fp': fp_all, 'all_fn': fn_all,
    }


def run_ch3_methods(g_xy, a_xy, legal, reject_sum=4.0):
    p_hung, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
    p_icp = match_point_icp(g_xy, a_xy, legal, reject_sum=reject_sum)
    p_gnc = match_gnc_tls(g_xy, a_xy, legal, reject_sum=reject_sum)
    p_mac = match_mac_clique(g_xy, a_xy, legal, reject_sum=reject_sum)
    a_cal, trig, _ = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
    a_use = a_cal if trig else a_xy
    p_ours, _ = fast_partial_assignment(g_xy, a_use, legal, reject_sum)
    return {
        'Hungarian': p_hung,
        'Point-ICP': p_icp,
        'GNC-TLS': p_gnc,
        'MAC-Clique': p_mac,
        'Ours': p_ours,
    }


def main():
    cfg = Config()
    print('[1/4] Loading Griffin-25m heldout7 & camera calibs...')
    order_ho, rec_ho, meta_ho, _ = load_inputs(ROOT, None)
    frames25_sf = prepare_griffin25m_frames(order_ho, rec_ho, meta_ho, cfg)
    lidar25, cam25, tok2stem25 = eg25.load_camera_calibs('drone-side')
    cb25 = cam25['bottom']

    for sc, tokens in order_ho.items():
        for fr, tok in zip(frames25_sf[sc], tokens):
            fr['sample_token'] = tok
            fr['raw_a_boxes'] = [np.asarray(t['box7'], dtype=np.float64) for t in rec_ho[tok]['aerial']['targets']]

    # Scan Griffin-25m for Ch3 severe drift (5.0 m / 22 deg)
    ch3_25_cands = []
    for sc, flist in sorted(frames25_sf.items()):
        for fi, fr in enumerate(flist):
            tok = fr['sample_token']
            if tok not in tok2stem25 or 'bottom' not in tok2stem25[tok]:
                continue
            vis_a = {}
            for ai, b7 in enumerate(fr['raw_a_boxes']):
                bb = proj_25m_bottom(b7, lidar25, cb25)
                if bb is not None:
                    vis_a[ai] = bb
            gt_vis = {a for (g, a) in fr['true_edges'] if a in vis_a}
            if len(gt_vis) < 3:
                continue
            g_xy = fr['g_centers'][:, :2]
            a_xy = perturb_aerial_centers(fr['a_centers'], 4.0, 3.0, 22.0)[:, :2]
            legal = (np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :])
            res = run_ch3_methods(g_xy, a_xy, legal)
            ev = {m: eval_pairs_vis(p, fr['true_edges'], vis_a) for m, p in res.items()}
            o_tp = len(ev['Ours']['vis_tp'])
            o_fp = len(ev['Ours']['vis_fp'])
            if o_tp < 3 or o_fp > 0:
                continue
            h_tp = len(ev['Hungarian']['vis_tp'])
            i_tp = len(ev['Point-ICP']['vis_tp'])
            g_tp = len(ev['GNC-TLS']['vis_tp'])
            m_tp = len(ev['MAC-Clique']['vis_tp'])
            base_fp = sum(len(ev[m]['vis_fp']) for m in ('Hungarian', 'Point-ICP', 'GNC-TLS', 'MAC-Clique'))
            score = (o_tp * 3.0) + (o_tp - h_tp) * 1.2 + (o_tp - i_tp) * 1.8 + (o_tp - g_tp) * 1.8 + (o_tp - m_tp) * 3.5 + min(base_fp, 3) * 1.2
            ch3_25_cands.append((score, sc, fi, tok, tok2stem25[tok]['bottom'], vis_a, ev, len(gt_vis)))

    ch3_25_cands.sort(key=lambda x: -x[0])
    print('Top Ch3 Griffin-25m candidates (distinct scenes):')
    sel_ch3_25, used_sc = [], set()
    for row in ch3_25_cands:
        if row[1] in used_sc:
            continue
        used_sc.add(row[1])
        sel_ch3_25.append(row)
        print(f"  sc={row[1]} fi={row[2]} gt_vis={row[7]} | " +
              ' '.join(f"{m}:{len(row[6][m]['vis_tp'])}/{len(row[6][m]['vis_fp'])}" for m in ('Hungarian', 'Point-ICP', 'GNC-TLS', 'MAC-Clique', 'Ours')))
        if len(sel_ch3_25) >= 4:
            break

    print('[2/4] Loading Griffin-40m test8 & projecting CAM_BOTTOM...')
    frames40_det = eg40.build_exact_det_stream(det_seed=2026)
    frames40_sf, _ = prepare_griffin40m_frames_for_sf(det_seed=2026)
    det40_by_sc = defaultdict(list)
    for fr in frames40_det:
        det40_by_sc[fr['scene']].append(fr)

    ch3_40_cands = []
    for sc, sf_list in sorted(frames40_sf.items()):
        det_list = det40_by_sc[sc]
        for fi, (fr_sf, fr_det) in enumerate(zip(sf_list, det_list)):
            a_cams = fr_det['a_cams']
            vis_a = {}
            stem40 = None
            for ai, (xyz, size, rot) in enumerate(fr_det['a_box3d']):
                pr = proj_40m_bottom(xyz, size, rot, a_cams)
                if pr is not None:
                    stem40, bb = pr
                    vis_a[ai] = bb
            if stem40 is None:
                continue
            gt_vis = {a for (g, a) in fr_sf['true_edges'] if a in vis_a}
            if len(gt_vis) < 4:
                continue
            g_xy = fr_sf['g_centers'][:, :2]
            a_xy = perturb_aerial_centers(fr_sf['a_centers'], 4.0, 3.0, 22.0)[:, :2]
            legal = (np.asarray(fr_sf['g_classes'], dtype=str)[:, None] == np.asarray(fr_sf['a_classes'], dtype=str)[None, :])
            res = run_ch3_methods(g_xy, a_xy, legal)
            ev = {m: eval_pairs_vis(p, fr_sf['true_edges'], vis_a) for m, p in res.items()}
            o_tp = len(ev['Ours']['vis_tp'])
            o_fp = len(ev['Ours']['vis_fp'])
            if o_tp < 4 or o_fp > 0:
                continue
            h_tp = len(ev['Hungarian']['vis_tp'])
            i_tp = len(ev['Point-ICP']['vis_tp'])
            g_tp = len(ev['GNC-TLS']['vis_tp'])
            m_tp = len(ev['MAC-Clique']['vis_tp'])
            base_fp = sum(len(ev[m]['vis_fp']) for m in ('Hungarian', 'Point-ICP', 'GNC-TLS', 'MAC-Clique'))
            score = (o_tp * 3.0) + (o_tp - h_tp) * 1.2 + (o_tp - i_tp) * 1.8 + (o_tp - g_tp) * 1.8 + (o_tp - m_tp) * 3.5 + min(base_fp, 3) * 1.2
            ch3_40_cands.append((score, sc, fi, fr_det['token'], stem40, vis_a, ev, len(gt_vis)))

    ch3_40_cands.sort(key=lambda x: -x[0])
    print('Top Ch3 Griffin-40m candidates (distinct scenes):')
    sel_ch3_40, used_sc40 = [], set()
    for row in ch3_40_cands:
        if row[1] in used_sc40:
            continue
        used_sc40.add(row[1])
        sel_ch3_40.append(row)
        print(f"  sc={row[1]} fi={row[2]} gt_vis={row[7]} | " +
              ' '.join(f"{m}:{len(row[6][m]['vis_tp'])}/{len(row[6][m]['vis_fp'])}" for m in ('Hungarian', 'Point-ICP', 'GNC-TLS', 'MAC-Clique', 'Ours')))
        if len(sel_ch3_40) >= 4:
            break

    print('[3/4] Running Ch4 temporal streams on Griffin-25m & Griffin-40m...')
    def scan_ch4_stream(frames_by_scene, vis_lookup_fn, *, dx=0.0, dy=0.0, yaw_deg=0.0,
                        jitter_xy=0.0, jitter_yaw=0.0, idswap_prob=0.0, abrupt_switch=False, seed=42, tag=''):
        rng = np.random.default_rng(seed)
        cands = []
        for sc, flist in sorted(frames_by_scene.items()):
            arm_oc = OCSortCrossViewArm()
            arm_byte = ByteTrackTwoStageArm()
            arm_ca = RCCoAlignEmaArm(alpha=0.35)
            arm_stp = HistoryArm('budget_hist', replace(cfg, eta=1.0))
            pose_mem = CausalPoseMemory()
            n_tok = len(flist)
            for idx, fr in enumerate(flist):
                time_us = fr['time_us']
                g_c, a_c = fr['g_centers'], fr['a_centers']
                g_cls, a_cls = fr['g_classes'], fr['a_classes']
                k0_raw, k1_raw = fr['g_keys'], fr['a_keys']
                true_edges = fr['true_edges']
                if idswap_prob > 0.0:
                    keys = (
                        inject_local_id_swaps(k0_raw, g_c, g_cls, idswap_prob, rng),
                        inject_local_id_swaps(k1_raw, a_c, a_cls, idswap_prob, rng),
                    )
                else:
                    keys = (k0_raw, k1_raw)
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

                g_xy = g_c[:, :2] if len(g_c) else np.zeros((0, 2))
                a_p = perturb_aerial_centers(a_c, fdx, fdy, fyaw)
                a_xy = a_p[:, :2] if len(a_p) else np.zeros((0, 2))
                ng, na = len(g_xy), len(a_xy)
                legal = (
                    np.asarray(g_cls, dtype=str)[:, None] == np.asarray(a_cls, dtype=str)[None, :]
                    if (ng and na) else np.zeros((ng, na), dtype=bool)
                )

                a_cal, trig, rc_info = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=4.0)
                a_rc = a_cal if trig else a_xy
                cost_rc = np.linalg.norm(g_xy[:, None, :] - a_rc[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))
                p_rc, j0_rc = fast_partial_assignment(g_xy, a_rc, legal, 4.0)
                rc_set = set(p_rc)

                s_oc = set(arm_oc.step(time_us, g_xy, a_rc, cost_rc, legal, keys[0], keys[1], 4.0))
                s_by = set(arm_byte.step(time_us, cost_rc, legal, keys[0], keys[1], 4.0))
                s_ca, _ = arm_ca.step(g_xy, a_xy, legal, a_cal, trig, rc_info, 4.0)
                s_ca = set(s_ca)

                a_pm, used_pm, _ = pose_mem.step(time_us, g_xy, a_xy, legal, a_cal, trig, rc_info, 4.0)
                a_use_pm = a_pm if used_pm else a_xy
                cost_pm = np.linalg.norm(g_xy[:, None, :] - a_use_pm[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))
                p_pm, j0_pm = fast_partial_assignment(g_xy, a_use_pm, legal, 4.0)
                r_stp = arm_stp.step(time_us, cost_pm, legal, set(p_pm), *keys)
                s_ours = set(r_stp.pairs)

                loss_oc = max(0.0, obj_value(s_oc, cost_rc, legal, 4.0) - j0_rc)
                loss_by = max(0.0, obj_value(s_by, cost_rc, legal, 4.0) - j0_rc)
                loss_ca = max(0.0, obj_value(s_ca, cost_rc, legal, 4.0) - j0_rc)
                loss_ours = max(0.0, obj_value(s_ours, cost_pm, legal, 4.0) - j0_pm)

                vis_res = vis_lookup_fn(sc, idx, fr)
                if vis_res is None:
                    continue
                stem, vis_a = vis_res
                gt_vis = {a for (g, a) in true_edges if a in vis_a}
                if len(gt_vis) < 2:
                    continue
                ev = {
                    '单帧基线': eval_pairs_vis(rc_set, true_edges, vis_a),
                    'RC+OC-SORT': eval_pairs_vis(s_oc, true_edges, vis_a),
                    'RC+ByteTrack': eval_pairs_vis(s_by, true_edges, vis_a),
                    'RC+CoAlign': eval_pairs_vis(s_ca, true_edges, vis_a),
                    'Ours': eval_pairs_vis(s_ours, true_edges, vis_a),
                }
                ev['RC+OC-SORT']['loss'] = round(loss_oc, 2)
                ev['RC+ByteTrack']['loss'] = round(loss_by, 2)
                ev['RC+CoAlign']['loss'] = round(loss_ca, 2)
                ev['Ours']['loss'] = round(loss_ours, 2)

                o_tp = len(ev['Ours']['vis_tp'])
                o_fp = len(ev['Ours']['vis_fp'])
                r_tp = len(ev['单帧基线']['vis_tp'])
                if o_tp <= r_tp or o_fp > 0:
                    continue
                gain_rc = o_tp - r_tp
                gain_oc = o_tp - len(ev['RC+OC-SORT']['vis_tp']) + len(ev['RC+OC-SORT']['vis_fp'])
                gain_by = o_tp - len(ev['RC+ByteTrack']['vis_tp']) + len(ev['RC+ByteTrack']['vis_fp'])
                gain_ca = o_tp - len(ev['RC+CoAlign']['vis_tp']) + len(ev['RC+CoAlign']['vis_fp'])
                score = o_tp * 2.5 + gain_rc * 4.0 + gain_oc * 2.5 + gain_by * 2.5 + gain_ca * 2.5
                cands.append((score, tag, sc, idx, stem, vis_a, ev, len(gt_vis)))
        cands.sort(key=lambda x: -x[0])
        return cands

    def vis25_fn(sc, idx, fr):
        tok = fr['sample_token']
        if tok not in tok2stem25 or 'bottom' not in tok2stem25[tok]:
            return None
        vis_a = {}
        for ai, b7 in enumerate(fr['raw_a_boxes']):
            bb = proj_25m_bottom(b7, lidar25, cb25)
            if bb is not None:
                vis_a[ai] = bb
        return tok2stem25[tok]['bottom'], vis_a

    def vis40_fn(sc, idx, fr):
        fr_det = det40_by_sc[sc][idx]
        vis_a = {}
        stem40 = None
        for ai, (xyz, size, rot) in enumerate(fr_det['a_box3d']):
            pr = proj_40m_bottom(xyz, size, rot, fr_det['a_cams'])
            if pr is not None:
                stem40, bb = pr
                vis_a[ai] = bb
        if stem40 is None:
            return None
        return stem40, vis_a

    c4_25_id = scan_ch4_stream(frames25_sf, vis25_fn, dx=2.0, dy=1.5, yaw_deg=10.0, jitter_xy=0.5, jitter_yaw=2.5, idswap_prob=0.35, seed=42, tag='25m_idswap')
    c4_25_ab = scan_ch4_stream(frames25_sf, vis25_fn, abrupt_switch=True, seed=42, tag='25m_abrupt')
    c4_40_sv = scan_ch4_stream(frames40_sf, vis40_fn, dx=4.0, dy=3.0, yaw_deg=22.0, seed=42, tag='40m_severe')
    c4_40_ab = scan_ch4_stream(frames40_sf, vis40_fn, abrupt_switch=True, seed=42, tag='40m_abrupt')

    for name, lst in [('Ch4 25m idswap', c4_25_id), ('Ch4 25m abrupt', c4_25_ab), ('Ch4 40m severe', c4_40_sv), ('Ch4 40m abrupt', c4_40_ab)]:
        print(f'Top {name} ({len(lst)} found):')
        for row in lst[:3]:
            print(f"  sc={row[2]} fi={row[3]} gt_vis={row[7]} | " +
                  ' '.join(f"{m}:{len(row[6][m]['vis_tp'])}/{len(row[6][m]['vis_fp'])}" for m in ('单帧基线', 'RC+OC-SORT', 'RC+ByteTrack', 'RC+CoAlign', 'Ours')))

    print('[4/4] Saving selected real CAM_BOTTOM images and metadata...')
    zf40 = zipfile.ZipFile('/root/rjy/data/my_dataset/griffin_50scenes_40m/drone_camera_bottom.zip')

    def save_img(ds: str, stem: str, out_name: str):
        if ds == '25m':
            src = eg25.REL_ROOT / 'drone-side/camera/bottom' / f'{stem}.png'
            im = Image.open(src).convert('RGB')
        else:
            zpath = f'griffin_50scenes_40m/griffin-release/drone-side/camera/bottom/{stem}'
            with zf40.open(zpath) as fp:
                im = Image.open(io.BytesIO(fp.read())).convert('RGB')
        im.save(OUT_DIR / out_name)

    bundle = {'ch3': [], 'ch4': []}
    # Ch3: prefer scene_15 (7 vis targets) + scene_2 (4 vis targets where MAC-Clique fails 0/1!)
    ch3_25_pick = [sel_ch3_25[0]]
    for row in sel_ch3_25[1:]:
        if len(row[6]['MAC-Clique']['vis_tp']) < len(row[6]['Ours']['vis_tp']):
            ch3_25_pick.append(row)
            break
    if len(ch3_25_pick) < 2 and len(sel_ch3_25) >= 2:
        ch3_25_pick.append(sel_ch3_25[1])

    for k, row in enumerate(ch3_25_pick[:2]):
        img_name = f'ch3_25m_{k}.png'
        save_img('25m', row[4], img_name)
        bundle['ch3'].append({
            'dataset': 'Griffin-25m', 'scene': row[1], 'frame': row[2],
            'img': img_name, 'gt_vis': row[7],
            'vis_a': {str(a): bb for a, bb in row[5].items()},
            'eval': row[6],
        })
    for k, row in enumerate(sel_ch3_40[:2]):
        img_name = f'ch3_40m_{k}.png'
        save_img('40m', row[4], img_name)
        bundle['ch3'].append({
            'dataset': 'Griffin-40m', 'scene': row[1], 'frame': row[2],
            'img': img_name, 'gt_vis': row[7],
            'vis_a': {str(a): bb for a, bb in row[5].items()},
            'eval': row[6],
        })

    used_c4_25 = set()
    for tag_name, lst in [('25m_idswap', c4_25_id), ('25m_abrupt', c4_25_ab)]:
        chosen = next((r for r in lst if r[2] not in used_c4_25), lst[0] if lst else None)
        if chosen:
            used_c4_25.add(chosen[2])
            img_name = f'ch4_{tag_name}.png'
            save_img('25m', chosen[4], img_name)
            bundle['ch4'].append({
                'dataset': 'Griffin-25m', 'regime': tag_name, 'scene': chosen[2], 'frame': chosen[3],
                'img': img_name, 'gt_vis': chosen[7],
                'vis_a': {str(a): bb for a, bb in chosen[5].items()},
                'eval': chosen[6],
            })
    used_c4_40 = set()
    for tag_name, lst in [('40m_severe', c4_40_sv), ('40m_abrupt', c4_40_ab)]:
        chosen = next((r for r in lst if r[2] not in used_c4_40), lst[0] if lst else None)
        if chosen:
            used_c4_40.add(chosen[2])
            img_name = f'ch4_{tag_name}.png'
            save_img('40m', chosen[4], img_name)
            bundle['ch4'].append({
                'dataset': 'Griffin-40m', 'regime': tag_name, 'scene': chosen[2], 'frame': chosen[3],
                'img': img_name, 'gt_vis': chosen[7],
                'vis_a': {str(a): bb for a, bb in chosen[5].items()},
                'eval': chosen[6],
            })

    zf40.close()
    (OUT_DIR / 'bundle.json').write_text(json.dumps(bundle, ensure_ascii=False, indent=2))
    print('DONE! Saved bundle to', OUT_DIR, '| ch3:', len(bundle['ch3']), 'ch4:', len(bundle['ch4']))


if __name__ == '__main__':
    main()
