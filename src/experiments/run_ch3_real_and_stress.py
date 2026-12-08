#!/usr/bin/env python3
"""Real Griffin 25m 5-scene (745 frame pairs) Ch3 R-E evaluation + controlled pose-drift stress test.

Strictly reuses experiments_real/ch3_relation/{solve_current_graph,search_near_optimal,relation_gate}
and experiments_real/ch4_budget_history/run_experiment geometry & GT evaluation conventions.
Zero GT leakage into matching; complete shared GT denominator preserved across all 745 frame pairs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import cos, sin, radians
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path('/root/rjy')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments_real.ch3_relation.solve_current_graph import solve_baseline
from experiments_real.ch3_relation.search_near_optimal import search_near_optimal
from experiments_real.ch3_relation.relation_gate import apply_relation_gate
from experiments_real.ch4_budget_history.run_experiment import (
    Detections,
    Inputs,
    RECORDS,
    SIDES,
    DATA,
    adjacency_change,
    edge_changes,
    edge_counts,
    evaluation_edges,
    reference_side,
)


def load_calib_inputs(root: Path, roster_path: Path, only_scene: str | None = None):
    roster = json.loads(roster_path.read_text(encoding='utf-8'))
    selected = {}
    for s in roster['scenes']:
        st, ns = s['converted_scene_token'], s['native_scene']
        if only_scene is None or only_scene in (st, ns):
            selected[st] = ns
    if not selected:
        raise ValueError(f'scene {only_scene} not in roster')

    inputs = Inputs(root)
    side_metas = []
    for side_dir, channel in SIDES.values():
        path = DATA / 'griffin-nuscenes' / side_dir / 'v1.0-trainval'
        native_path = DATA / 'griffin-release' / side_dir / 'scene_infos.json'
        samples = {x['token']: x for x in inputs.data(path / 'sample.json')}
        scenes = {x['token']: x for x in inputs.data(path / 'scene.json')}
        native = {x['name']: x['info']['frames'] for x in inputs.data(native_path)}
        sensors = {x['token']: x['channel'] for x in inputs.data(path / 'sensor.json')}
        cal = {x['token']: x for x in inputs.data(path / 'calibrated_sensor.json')}
        pose = {x['token']: x for x in inputs.data(path / 'ego_pose.json')}
        tokens = {t for t, x in samples.items() if x['scene_token'] in selected}
        anchors, transforms, gt = {}, {}, defaultdict(dict)
        for row in inputs.data(path / 'sample_data.json'):
            t = row['sample_token']
            if t not in tokens or not row['is_key_frame']:
                continue
            cs = cal[row['calibrated_sensor_token']]
            ch = sensors[cs['sensor_token']]
            if ch not in ('LIDAR_TOP', channel):
                continue
            if ch == channel:
                anchors[t] = Path(row['filename']).stem
            else:
                e = pose[row['ego_pose_token']]
                rc = Rotation.from_quat(np.roll(cs['rotation'], -1)).as_matrix()
                re = Rotation.from_quat(np.roll(e['rotation'], -1)).as_matrix()
                transforms[t] = (re @ rc, re @ cs['translation'] + e['translation'])
        for ann in inputs.data(path / 'sample_annotation.json'):
            t = ann['sample_token']
            if t in tokens:
                gt[t][ann['instance_token']] = ann
        side_metas.append((samples, scenes, anchors, transforms, gt, native))

    samples = side_metas[0][0]
    ordered = {
        sc: sorted((t for t, s in samples.items() if s['scene_token'] == sc),
                   key=lambda t: samples[t]['timestamp'])
        for sc in selected
    }
    needed = {t for ts in ordered.values() for t in ts}
    records = {}
    with (root / RECORDS).open('rb') as fp:
        for line in fp:
            rec = json.loads(line)
            t = rec['sample_token']
            if t in needed:
                records[t] = rec
    if len(records) != len(needed):
        raise ValueError(f'missing records: {len(records)}/{len(needed)}')
    return selected, ordered, records, tuple(side_metas)


def build_detections(record, side, transform):
    targets = record[side]['targets']
    ids = tuple(x['det_local_id'] for x in targets)
    labels = tuple(x['class'] for x in targets)
    boxes = np.asarray([x['box7'] for x in targets], dtype=np.float64).reshape(-1, 7)
    return Detections(labels, ids, boxes, *transform)


def same_side_lidar_distances_3d(boxes: np.ndarray) -> dict[tuple[int, int], float]:
    """SE(3)-invariant pairwise 3D gravity-center distances in each sensor's own LiDAR frame (metres)."""
    n = len(boxes)
    if n < 2:
        return {}
    centers = boxes[:, :3].copy()
    centers[:, 2] += 0.5 * boxes[:, 5]
    dists = {}
    for i in range(n):
        for k in range(i + 1, n):
            dists[(i, k)] = float(np.linalg.norm(centers[i] - centers[k]))
    return dists


def perturb_aerial_centers(aerial_centers: np.ndarray, dx: float, dy: float, yaw_deg: float) -> np.ndarray:
    """Apply controlled cross-view translation + yaw error around the scene centroid of aerial detections."""
    if len(aerial_centers) == 0 or (dx == 0.0 and dy == 0.0 and yaw_deg == 0.0):
        return aerial_centers.copy()
    out = aerial_centers.copy()
    pivot = out[:, :2].mean(axis=0)
    theta = radians(yaw_deg)
    c, s = cos(theta), sin(theta)
    rel = out[:, :2] - pivot
    rot_xy = np.column_stack((c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]))
    out[:, :2] = pivot + rot_xy + np.array([dx, dy], dtype=np.float64)
    return out


class EvalCfg:
    eval_bev_iou = 0.3


def run_condition(
    cond_name: str,
    selected: dict[str, str],
    ordered: dict[str, list[str]],
    records: dict,
    meta: tuple,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    yaw_deg: float = 0.0,
    jitter_xy: float = 0.0,
    jitter_yaw_deg: float = 0.0,
    seed: int = 42,
    reject_g: float = 2.0,
    reject_a: float = 2.0,
    epsilon_m: float = 1.0,
    scale_m: float = 2.0,
    q_min: int = 2,
    margin: float = 0.05,
    max_candidates: int = 128,
    max_nodes: int = 50000,
):
    rng = np.random.default_rng(seed)
    eval_cfg = EvalCfg()
    t0_all = time.perf_counter()

    # Pre-collect frames with ground-truth evaluation links (always unperturbed!)
    frame_rows = []
    status_counts_strict = Counter()
    status_counts_nomargin = Counter()
    search_status_counts = Counter()
    oracle_diag = Counter()

    t_base_total = 0.0
    t_search_total = 0.0
    t_gate_total = 0.0
    nodes_list = []
    cand_list = []

    arms_totals = {
        'current_only': Counter(),
        'relation_no_margin': Counter(),
        'relation_strict_gate': Counter(),
        'near_optimal_oracle_diag': Counter(),
    }
    switch_totals = {
        'relation_no_margin': Counter(),
        'relation_strict_gate': Counter(),
    }
    scene_arm_counts = {sc: {a: Counter() for a in arms_totals} for sc in selected}

    for sc, tokens in ordered.items():
        shared_centers_hist = []
        for t in tokens:
            rec = records[t]
            tf_g, tf_a = meta[0][3][t], meta[1][3][t]
            obs_g = build_detections(rec, 'ground', tf_g)
            obs_a = build_detections(rec, 'aerial', tf_a)
            gt_g, gt_a = meta[0][4].get(t, {}), meta[1][4].get(t, {})

            # Independent GT evaluation links (strictly unperturbed!)
            link_g = reference_side(rec, 'ground', gt_g, tf_g, obs_g, eval_cfg)
            link_a = reference_side(rec, 'aerial', gt_a, tf_a, obs_a, eval_cfg)
            shared = set(gt_g) & set(gt_a)
            true_edges = evaluation_edges(link_g, link_a, shared)
            n_gt = len(shared)
            n_detectable = len(true_edges)

            # Relative adjacency change (10-frame lag, exact same definition as Ch4)
            cur_gt_pos = {gid: gt_g[gid]['translation'] for gid in shared}
            if len(shared_centers_hist) >= 10:
                rho, rho_reason, _ = adjacency_change(shared_centers_hist[-10], cur_gt_pos)
            else:
                rho, rho_reason = None, 'no_earlier_frame_in_scene'
            shared_centers_hist.append(cur_gt_pos)

            # Perturb ONLY cross-view aerial centers for unary cost matrix (if stress test)
            fdx, fdy, fyaw = dx, dy, yaw_deg
            if jitter_xy > 0.0:
                fdx += float(rng.normal(0.0, jitter_xy))
                fdy += float(rng.normal(0.0, jitter_xy))
            if jitter_yaw_deg > 0.0:
                fyaw += float(rng.normal(0.0, jitter_yaw_deg))
            a_centers_used = perturb_aerial_centers(obs_a.centers, fdx, fdy, fyaw)

            ng, na = len(obs_g.ids), len(obs_a.ids)
            legal_edges = []
            if ng and na:
                dist_mat = np.linalg.norm(obs_g.centers[:, None, :2] - a_centers_used[None, :, :2], axis=2)
                for i in range(ng):
                    for j in range(na):
                        if obs_g.classes[i] == obs_a.classes[j]:
                            legal_edges.append((i, j, float(dist_mat[i, j])))

            # 1) Canonical baseline solve
            tb0 = time.perf_counter()
            base = solve_baseline(
                n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                reject_ground_m=reject_g, reject_aerial_m=reject_a,
            )
            t_base_total += time.perf_counter() - tb0
            base_set = set(base.pairs)

            # 2) Bounded near-optimal search
            ts0 = time.perf_counter()
            search = search_near_optimal(
                n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                reject_ground_m=reject_g, reject_aerial_m=reject_a,
                baseline_pairs=base.pairs, epsilon_m=epsilon_m,
                max_candidates=max_candidates, max_nodes=max_nodes,
            )
            t_search_total += time.perf_counter() - ts0
            search_status_counts[search.status] += 1
            nodes_list.append(search.nodes_visited)
            if search.candidate_count is not None:
                cand_list.append(search.candidate_count)

            # Same-side SE(3)-invariant LiDAR 3D distances (completely immune to cross-view pose drift!)
            g_dists = same_side_lidar_distances_3d(obs_g.boxes)
            a_dists = same_side_lidar_distances_3d(obs_a.boxes)

            # 3) Apply relation gate: (a) strict margin, (b) no margin (margin=0.0)
            tg0 = time.perf_counter()
            if search.status == 'complete':
                dec_strict = apply_relation_gate(
                    n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                    reject_ground_m=reject_g, reject_aerial_m=reject_a,
                    baseline_pairs=base.pairs, epsilon_m=epsilon_m, cover=search.cover,
                    ground_distances=g_dists, aerial_distances=a_dists,
                    scale_m=scale_m, q_min=q_min, margin=margin, geometry_qualified=True,
                )
                dec_nomargin = apply_relation_gate(
                    n_ground=ng, n_aerial=na, legal_edges=legal_edges,
                    reject_ground_m=reject_g, reject_aerial_m=reject_a,
                    baseline_pairs=base.pairs, epsilon_m=epsilon_m, cover=search.cover,
                    ground_distances=g_dists, aerial_distances=a_dists,
                    scale_m=scale_m, q_min=q_min, margin=0.0, geometry_qualified=True,
                )
            else:
                # Unverified search: fallback to certified baseline for full-denominator evaluation
                # (we ALSO log exact unverified count separately!)
                dec_strict = None
                dec_nomargin = None
            t_gate_total += time.perf_counter() - tg0

            strict_status = dec_strict.status if dec_strict is not None else f'unverified_{search.status}'
            nomargin_status = dec_nomargin.status if dec_nomargin is not None else f'unverified_{search.status}'
            status_counts_strict[strict_status] += 1
            status_counts_nomargin[nomargin_status] += 1

            strict_set = set(dec_strict.selected) if (dec_strict is not None and dec_strict.selected is not None) else base_set
            nomargin_set = set(dec_nomargin.selected) if (dec_nomargin is not None and dec_nomargin.selected is not None) else base_set

            # Post-hoc oracle diagnostic inside complete near-optimal set (NEVER used online)
            base_tp, base_fp, base_fn = edge_counts(base_set, true_edges, n_gt)
            base_err = base_fp + base_fn
            oracle_best_set = base_set
            if search.status == 'complete':
                best_key = (base_err, -base_tp)
                for cand in search.candidates:
                    cset = set(cand)
                    ctp, cfp, cfn = edge_counts(cset, true_edges, n_gt)
                    ckey = (cfp + cfn, -ctp)
                    if ckey < best_key:
                        best_key = ckey
                        oracle_best_set = cset
                if len(search.candidates) == 1:
                    oracle_diag['single_candidate'] += 1
                elif best_key < (base_err, -base_tp):
                    oracle_diag['has_strictly_better_candidate'] += 1
                    stp, sfp, sfn = edge_counts(strict_set, true_edges, n_gt)
                    if (sfp + sfn) < base_err:
                        oracle_diag['strict_gate_captured_gain'] += 1
                    elif strict_set != base_set and (sfp + sfn) > base_err:
                        oracle_diag['strict_gate_worsened_despite_opportunity'] += 1
                    else:
                        oracle_diag['strict_gate_missed_opportunity'] += 1
                else:
                    oracle_diag['multi_candidate_but_baseline_already_best'] += 1
            else:
                oracle_diag[f'unverified_{search.status}'] += 1

            frame_arms = {
                'current_only': base_set,
                'relation_no_margin': nomargin_set,
                'relation_strict_gate': strict_set,
                'near_optimal_oracle_diag': oracle_best_set,
            }
            arm_res = {}
            for aname, aset in frame_arms.items():
                tp, fp, fn = edge_counts(aset, true_edges, n_gt)
                arms_totals[aname]['tp'] += tp
                arms_totals[aname]['fp'] += fp
                arms_totals[aname]['fn'] += fn
                arms_totals[aname]['n_gt'] += n_gt
                arms_totals[aname]['n_detectable'] += n_detectable
                scene_arm_counts[sc][aname]['tp'] += tp
                scene_arm_counts[sc][aname]['fp'] += fp
                scene_arm_counts[sc][aname]['fn'] += fn
                arm_res[aname] = (tp, fp, fn)

            for aname, aset in [('relation_no_margin', nomargin_set), ('relation_strict_gate', strict_set)]:
                at, rf, af, rt = edge_changes(base_set, aset, true_edges)
                switch_totals[aname]['added_true'] += at
                switch_totals[aname]['removed_false'] += rf
                switch_totals[aname]['added_false'] += af
                switch_totals[aname]['removed_true'] += rt
                if aset != base_set:
                    switch_totals[aname]['changed_frames'] += 1

            frame_rows.append({
                'scene': selected[sc],
                'sample_token': t,
                'rho': rho,
                'strict_status': strict_status,
                'arm_res': arm_res,
            })

    def fmt_metrics(c: Counter):
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        det_rec = tp / c['n_detectable'] if c['n_detectable'] else 0.0
        return {
            'tp': tp, 'fp': fp, 'fn': fn, 'gt_shared': tp + fn,
            'detectable_gt': c['n_detectable'],
            'precision': round(prec, 6),
            'recall': round(rec, 6),
            'detectable_recall': round(det_rec, 6),
            'micro_f1': round(f1, 6),
        }

    # Stratify by rho (low / high / undefined)
    valid_rhos = [r['rho'] for r in frame_rows if r['rho'] is not None]
    rho_med = statistics.median(valid_rhos) if valid_rhos else None
    strata = {'low_change': [], 'high_change': [], 'undefined': []}
    for r in frame_rows:
        if r['rho'] is None:
            strata['undefined'].append(r)
        elif r['rho'] <= rho_med:
            strata['low_change'].append(r)
        else:
            strata['high_change'].append(r)

    strata_summary = {}
    for sname, srows in strata.items():
        sc_arms = {}
        for aname in arms_totals:
            tp = sum(r['arm_res'][aname][0] for r in srows)
            fp = sum(r['arm_res'][aname][1] for r in srows)
            fn = sum(r['arm_res'][aname][2] for r in srows)
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            sc_arms[aname] = {'tp': tp, 'fp': fp, 'fn': fn, 'micro_f1': round(f1, 6)}
        strata_summary[sname] = {'frames': len(srows), 'arms': sc_arms}

    per_scene = {}
    for sc, ns in selected.items():
        per_scene[ns] = {}
        for aname in ('current_only', 'relation_no_margin', 'relation_strict_gate'):
            c = scene_arm_counts[sc][aname]
            tp, fp, fn = c['tp'], c['fp'], c['fn']
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            per_scene[ns][aname] = {'tp': tp, 'fp': fp, 'fn': fn, 'micro_f1': round(f1, 6)}

    elapsed = time.perf_counter() - t0_all
    return {
        'condition': cond_name,
        'perturbation': {
            'dx_m': dx, 'dy_m': dy, 'yaw_deg': yaw_deg,
            'jitter_xy_m': jitter_xy, 'jitter_yaw_deg': jitter_yaw_deg, 'seed': seed,
        },
        'params': {
            'reject_g_m': reject_g, 'reject_a_m': reject_a,
            'epsilon_m': epsilon_m, 'scale_m': scale_m,
            'q_min': q_min, 'margin': margin,
            'max_candidates': max_candidates, 'max_nodes': max_nodes,
        },
        'frames': len(frame_rows),
        'rho_median': rho_med,
        'arms': {k: fmt_metrics(v) for k, v in arms_totals.items()},
        'switches_vs_current_only': {
            k: {
                **dict(v),
                'corrected': v['added_true'] + v['removed_false'],
                'worsened': v['added_false'] + v['removed_true'],
            }
            for k, v in switch_totals.items()
        },
        'search_status': dict(search_status_counts),
        'strict_gate_status': dict(status_counts_strict),
        'no_margin_status': dict(status_counts_nomargin),
        'oracle_opportunity_diag': dict(oracle_diag),
        'search_cost': {
            'mean_nodes': round(statistics.fmean(nodes_list), 2) if nodes_list else 0.0,
            'max_nodes': max(nodes_list) if nodes_list else 0,
            'mean_complete_candidates': round(statistics.fmean(cand_list), 2) if cand_list else 0.0,
            'max_complete_candidates': max(cand_list) if cand_list else 0,
            'baseline_solve_s': round(t_base_total, 4),
            'near_optimal_search_s': round(t_search_total, 4),
            'relation_gate_s': round(t_gate_total, 4),
            'total_wall_s': round(elapsed, 4),
        },
        'strata': strata_summary,
        'per_scene': per_scene,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    roster_path = ROOT / 'experiments_real/ch3_relation/griffin25m_calib_roster.json'
    selected, ordered, records, meta = load_calib_inputs(ROOT, roster_path, args.scene)

    conditions = [
        ('C0_clean_native', dict(dx=0.0, dy=0.0, yaw_deg=0.0)),
        ('C1_drift_1.0m_3deg', dict(dx=1.0, dy=0.5, yaw_deg=3.0)),
        ('C2_drift_1.8m_6deg', dict(dx=1.5, dy=-1.0, yaw_deg=6.0)),
        ('C3_drift_2.5m_10deg', dict(dx=2.0, dy=1.5, yaw_deg=10.0)),
        ('C4_jitter_1.2m_5deg', dict(jitter_xy=1.2, jitter_yaw_deg=5.0, seed=42)),
    ]

    results = []
    for name, kwargs in conditions:
        res = run_condition(name, selected, ordered, records, meta, **kwargs)
        results.append(res)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({'scenes': selected, 'results': results}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'WROTE {out_path} ({len(results)} conditions)')


if __name__ == '__main__':
    main()
