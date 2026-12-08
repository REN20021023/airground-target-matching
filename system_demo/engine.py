#!/usr/bin/env python3
"""AirGround-Align Studio v6.0 — Multi-Dataset Core Algorithm Engine & SQLite Audit Ledger.

Wraps the frozen Chapter 3 (Stage 1-2 RC kernel + RANSAC+SafeGate comparison) and
Chapter 4 (Budget-Hist / Budget-ST-RC / Budget-ST-RC+) algorithms across ALL THREE
core datasets with zero GT leakage in inference and persistent SQLite run auditing:
  1) griffin25m_7scenes     : 7 downstream held-out scenes (1,043 frames, camera 3D pred boxes)
  2) griffin25m_unseen_val  : 10 official unseen val scenes (1,490 frames, ZERO detector train overlap)
  3) v2u4real_val           : 9 real-world Vehicle+UAV LiDAR annotation-center scenes (2,474 frames)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import numpy as np

ROOT = Path('/root/rjy')
for p in (str(ROOT), '/tmp/rjy_work'):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments_real.ch4_budget_history.run_experiment import (
    Config, HistoryArm, SIDES, Tracker, detections, evaluation_edges,
    load_inputs, reference_side,
)
from run_ch3_real_and_stress import perturb_aerial_centers, same_side_lidar_distances_3d
from run_ch3_rc_re_breakthrough import (
    fast_partial_assignment, match_point_icp, match_spectral_gm,
    rigid_consensus_calibrate,
)
from run_ch4_st_synergy_suite import inject_local_id_swaps
from run_ch4_v4_breakthrough_suite import CausalPoseMemory
from run_v5_ch3_ch4_calibrated_showdown import match_ransac_2pt_safegate

DATASET_CATALOG = [
    {
        'id': 'griffin25m_7scenes',
        'label': 'Griffin-25m 下游 7 景留出 (1,043 帧 · 仿真视觉3D预测框)',
        'modality': 'CARLA-AirSim Camera 3D Predicted Boxes (downstream held-out)',
        'n_scenes': 7,
        'n_frames': 1043,
    },
    {
        'id': 'griffin25m_unseen_val',
        'label': 'Griffin-25m 官方未见 val (10 景 1,490 帧 · 零训练集重合)',
        'modality': 'CARLA-AirSim Camera 3D Predicted Boxes (official unseen val, 0/1490 overlap)',
        'n_scenes': 10,
        'n_frames': 1490,
    },
    {
        'id': 'v2u4real_val',
        'label': 'V2U4Real 实采车-机标注中心 (CVPR 2026 · 9 景 2,474 帧)',
        'modality': 'Real-World Vehicle+UAV Ouster LiDAR Annotation Box Centers (CVPR 2026)',
        'n_scenes': 9,
        'n_frames': 2474,
    },
]


class AlignStudioEngine:
    """Thread-safe multi-dataset inference & evaluation engine for AirGround-Align Studio v6.0."""

    def __init__(self, db_path: Path | None = None):
        self.cfg = Config()
        self.order, self.records, self.meta, _ = load_inputs(ROOT, None)
        self.scenes = sorted(self.order.keys())
        self._extra_datasets: dict[str, dict[str, list[dict]]] = {}
        self.db_path = db_path or (Path(__file__).resolve().parent / 'runs.db')
        self._init_db()
        self.config_digest = sha256(json.dumps({
            'version': '6.0.0',
            'reject_ground_m': self.cfg.reject_ground_m,
            'reject_aerial_m': self.cfg.reject_aerial_m,
            'lambda_max': self.cfg.lambda_max,
            'eta_default': 1.0,
            'tmax': self.cfg.tmax,
            'tau': self.cfg.tau,
            'delta': self.cfg.delta,
            'kappa': self.cfg.kappa,
            'datasets': [d['id'] for d in DATASET_CATALOG],
            'scenes': self.scenes,
        }, sort_keys=True).encode('utf-8')).hexdigest()[:16]

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    scene TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL
                )
            ''')
            conn.commit()

    def _log_run(self, mode: str, scene: str, params: dict, summary: dict, latency_ms: float) -> int:
        ts = datetime.now(timezone.utc).isoformat(timespec='seconds')
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                'INSERT INTO runs (created_at, mode, scene, params_json, summary_json, latency_ms) VALUES (?, ?, ?, ?, ?, ?)',
                (ts, mode, scene, json.dumps(params, ensure_ascii=False), json.dumps(summary, ensure_ascii=False), round(latency_ms, 3)),
            )
            conn.commit()
            return int(cur.lastrowid)

    def _get_extra_dataset(self, dataset: str) -> dict[str, list[dict]]:
        if dataset in self._extra_datasets:
            return self._extra_datasets[dataset]
        if dataset == 'griffin25m_unseen_val':
            from run_v6_comprehensive_audit_suite import load_griffin25m_official_val
            frames_by_scene, _ = load_griffin25m_official_val()
            self._extra_datasets[dataset] = frames_by_scene
            return frames_by_scene
        if dataset == 'v2u4real_val':
            from run_v5_v2u4real_realworld_suite import load_v2u4real_val
            frames_by_scene, _ = load_v2u4real_val()
            self._extra_datasets[dataset] = frames_by_scene
            return frames_by_scene
        raise ValueError(f'Unknown dataset: {dataset}')

    def list_datasets(self) -> list[dict[str, Any]]:
        return list(DATASET_CATALOG)

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                'SELECT id, created_at, mode, scene, params_json, summary_json, latency_ms FROM runs ORDER BY id DESC LIMIT ?',
                (limit,),
            ).fetchall()
        return [
            {
                'id': r[0], 'created_at': r[1], 'mode': r[2], 'scene': r[3],
                'params': json.loads(r[4]), 'summary': json.loads(r[5]), 'latency_ms': r[6],
            }
            for r in rows
        ]

    def list_scenes(self, dataset: str = 'griffin25m_7scenes') -> list[dict[str, Any]]:
        if dataset == 'griffin25m_7scenes':
            return [{'scene': sc, 'n_frames': len(self.order[sc])} for sc in self.scenes]
        ds = self._get_extra_dataset(dataset)
        return [{'scene': sc, 'n_frames': len(ds[sc])} for sc in sorted(ds.keys())]

    def _extract_frame_g25m(self, scene: str, frame_idx: int):
        tokens = self.order[scene]
        idx = max(0, min(frame_idx, len(tokens) - 1))
        t = tokens[idx]
        rec = self.records[t]
        time_us = self.meta[0][0][t]['timestamp']
        tfs = [side[3][t] for side in self.meta]
        obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
        gt = [side[4].get(t, {}) for side in self.meta]
        links = [reference_side(rec, s, a, tf, o, self.cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
        shared = set(gt[0]) & set(gt[1])
        true_edges = evaluation_edges(*links, shared)
        return idx, t, time_us, obs, true_edges, len(shared)

    def run_frame(
        self,
        scene: str,
        frame_idx: int,
        dx: float = 0.0,
        dy: float = 0.0,
        yaw_deg: float = 0.0,
        include_baselines: bool = True,
        log_db: bool = True,
        dataset: str = 'griffin25m_7scenes',
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        reject_sum = self.cfg.reject_ground_m + self.cfg.reject_aerial_m

        if dataset == 'griffin25m_7scenes':
            if scene not in self.order:
                raise ValueError(f'Unknown scene: {scene}')
            idx, tok, time_us, obs, true_edges, n_gt = self._extract_frame_g25m(scene, frame_idx)
            g_c3 = obs[0].centers
            a_c3 = obs[1].centers
            g_cls = list(obs[0].classes)
            a_cls = list(obs[1].classes)
            g_boxes = obs[0].boxes
            a_boxes = obs[1].boxes
        else:
            ds = self._get_extra_dataset(dataset)
            if scene not in ds:
                raise ValueError(f'Unknown scene {scene} in dataset {dataset}')
            flist = ds[scene]
            idx = max(0, min(frame_idx, len(flist) - 1))
            fr = flist[idx]
            tok = fr.get('token', f'{scene}:{idx:04d}')
            time_us = fr['time_us']
            g_c3 = fr['g_centers']
            a_c3 = fr['a_centers']
            g_cls = list(fr['g_classes'])
            a_cls = list(fr['a_classes'])
            true_edges = fr['true_edges']
            n_gt = fr['n_gt']
            g_boxes = a_boxes = None

        g_xy = g_c3[:, :2] if len(g_c3) else np.zeros((0, 2))
        a_pert = perturb_aerial_centers(a_c3, dx, dy, yaw_deg) if len(a_c3) else np.zeros((0, 3))
        a_xy = a_pert[:, :2] if len(a_pert) else np.zeros((0, 2))
        ng, na = len(g_cls), len(a_cls)
        legal = (
            np.asarray(g_cls, dtype=str)[:, None] == np.asarray(a_cls, dtype=str)[None, :]
            if (ng and na) else np.zeros((ng, na), dtype=bool)
        )

        # Hungarian
        t_h0 = time.perf_counter()
        p_hung, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
        ms_hung = (time.perf_counter() - t_h0) * 1000.0

        # RC-RE+ (Stage 1-2 kernel)
        t_rc0 = time.perf_counter()
        a_cal, trig, rc_info = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
        p_rc, _ = fast_partial_assignment(g_xy, a_cal, legal, reject_sum) if trig else (p_hung, 0.0)
        ms_rc = (time.perf_counter() - t_rc0) * 1000.0

        results_map = {'hungarian': (p_hung, ms_hung), 'rc_re_plus': (p_rc, ms_rc)}

        if include_baselines:
            t_i0 = time.perf_counter()
            p_icp = match_point_icp(g_xy, a_xy, legal, reject_sum)
            ms_icp = (time.perf_counter() - t_i0) * 1000.0

            t_s0 = time.perf_counter()
            if g_boxes is not None and a_boxes is not None:
                gd = same_side_lidar_distances_3d(g_boxes)
                ad = same_side_lidar_distances_3d(a_boxes)
            else:
                gd = {(i, k): float(np.linalg.norm(g_c3[i] - g_c3[k])) for i in range(len(g_c3)) for k in range(i + 1, len(g_c3))}
                ad = {(j, l): float(np.linalg.norm(a_pert[j] - a_pert[l])) for j in range(len(a_pert)) for l in range(j + 1, len(a_pert))}
            p_sgm = match_spectral_gm(g_xy, a_xy, legal, gd, ad)
            ms_sgm = (time.perf_counter() - t_s0) * 1000.0

            t_r0 = time.perf_counter()
            p_ran = match_ransac_2pt_safegate(g_xy, a_xy, legal, reject_sum=reject_sum)
            ms_ran = (time.perf_counter() - t_r0) * 1000.0

            results_map['point_icp'] = (p_icp, ms_icp)
            results_map['spectral_gm'] = (p_sgm, ms_sgm)
            results_map['ransac_safegate'] = (p_ran, ms_ran)

        def score(pairs_tup, ms_val):
            ps = set(pairs_tup)
            tp = len(ps & true_edges)
            fp = len(ps - true_edges)
            fn = n_gt - tp
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            return {
                'pairs': [list(e) for e in sorted(ps)],
                'tp': tp, 'fp': fp, 'fn': fn,
                'precision': round(prec, 4), 'recall': round(rec, 4), 'f1': round(f1, 4),
                'latency_ms': round(ms_val, 3),
            }

        methods_out = {k: score(v[0], v[1]) for k, v in results_map.items()}
        total_ms = (time.perf_counter() - t0) * 1000.0
        resp = {
            'dataset': dataset,
            'scene': scene,
            'frame_idx': idx,
            'sample_token': tok,
            'time_us': time_us,
            'drift': {'dx': dx, 'dy': dy, 'yaw_deg': yaw_deg},
            'n_ground': ng, 'n_aerial': na, 'n_shared_gt': n_gt,
            'g_xy': [[round(float(x), 3), round(float(y), 3)] for x, y in g_xy],
            'a_xy_pert': [[round(float(x), 3), round(float(y), 3)] for x, y in a_xy],
            'a_xy_cal': [[round(float(x), 3), round(float(y), 3)] for x, y in a_cal],
            'g_classes': g_cls,
            'a_classes': a_cls,
            'true_edges': [list(e) for e in sorted(true_edges)],
            'rc_triggered': bool(trig),
            'rc_info': rc_info,
            'methods': methods_out,
            'total_latency_ms': round(total_ms, 3),
        }
        if log_db:
            run_id = self._log_run(
                'single_frame', f'{dataset}:{scene}',
                {'dataset': dataset, 'frame_idx': idx, 'dx': dx, 'dy': dy, 'yaw_deg': yaw_deg},
                {'rc_triggered': bool(trig), 'hung_f1': methods_out['hungarian']['f1'], 'rc_f1': methods_out['rc_re_plus']['f1']},
                ms_rc,
            )
            resp['run_id'] = run_id
        return resp

    def run_sequence(
        self,
        scene: str,
        dx: float = 0.0,
        dy: float = 0.0,
        yaw_deg: float = 0.0,
        jitter_xy: float = 0.0,
        jitter_yaw: float = 0.0,
        idswap_prob: float = 0.0,
        abrupt_switch: bool = False,
        eta: float = 1.0,
        seed: int = 42,
        log_db: bool = True,
        dataset: str = 'griffin25m_7scenes',
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        cfg = self.cfg
        reject_sum = cfg.reject_ground_m + cfg.reject_aerial_m
        arm_fix20 = HistoryArm('fixed_hist', replace(cfg, lambda_max=2.0))
        arm_b = HistoryArm('budget_hist', replace(cfg, eta=eta))
        arm_st = HistoryArm('budget_hist', replace(cfg, eta=eta))
        arm_stp = HistoryArm('budget_hist', replace(cfg, eta=eta))
        pose_mem = CausalPoseMemory()

        methods = ('no_hist', 'fixed_2.0', 'budget_hist', 'rc_re_plus', 'budget_st_rc', 'budget_st_rc_plus')
        totals = {m: Counter() for m in methods}
        max_loss = {'fixed_2.0': 0.0, 'budget_hist': 0.0, 'budget_st_rc': 0.0, 'budget_st_rc_plus': 0.0}
        over_eta = {'fixed_2.0': 0, 'budget_hist': 0, 'budget_st_rc': 0, 'budget_st_rc_plus': 0}
        frame_lat_ms = []
        trajectory = []
        pose_assists = 0

        if dataset == 'griffin25m_7scenes':
            if scene not in self.order:
                raise ValueError(f'Unknown scene: {scene}')
            trackers = [Tracker(f'{scene}/{s}', cfg) for s in SIDES]
            tokens = self.order[scene]
            n_tok = len(tokens)
            iter_items = enumerate(tokens)
        else:
            ds = self._get_extra_dataset(dataset)
            if scene not in ds:
                raise ValueError(f'Unknown scene {scene} in dataset {dataset}')
            flist = ds[scene]
            n_tok = len(flist)
            iter_items = enumerate(flist)
            trackers = None

        for idx, item in iter_items:
            tf0 = time.perf_counter()
            if dataset == 'griffin25m_7scenes':
                t = item
                rec = self.records[t]
                time_us = self.meta[0][0][t]['timestamp']
                tfs = [side[3][t] for side in self.meta]
                obs = [detections(rec, s, tf) for s, tf in zip(SIDES, tfs)]
                gt = [side[4].get(t, {}) for side in self.meta]
                links = [reference_side(rec, s, a, tf, o, cfg) for s, a, tf, o in zip(SIDES, gt, tfs, obs)]
                shared = set(gt[0]) & set(gt[1])
                true_edges = evaluation_edges(*links, shared)
                n_gt = len(shared)
                g_c3, a_c3 = obs[0].centers, obs[1].centers
                g_cls, a_cls = obs[0].classes, obs[1].classes
                keys_raw = [tr.update(o, time_us) for tr, o in zip(trackers, obs)]
            else:
                fr = item
                time_us = fr['time_us']
                true_edges = fr['true_edges']
                n_gt = fr['n_gt']
                g_c3, a_c3 = fr['g_centers'], fr['a_centers']
                g_cls, a_cls = fr['g_classes'], fr['a_classes']
                keys_raw = [fr['g_keys'], fr['a_keys']]

            if idswap_prob > 0.0:
                keys = (
                    inject_local_id_swaps(keys_raw[0], g_c3, g_cls, idswap_prob, rng),
                    inject_local_id_swaps(keys_raw[1], a_c3, a_cls, idswap_prob, rng),
                )
            else:
                keys = (keys_raw[0], keys_raw[1])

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

            g_xy = g_c3[:, :2] if len(g_c3) else np.zeros((0, 2))
            a_pert = perturb_aerial_centers(a_c3, fdx, fdy, fyaw) if len(a_c3) else np.zeros((0, 3))
            a_xy = a_pert[:, :2] if len(a_pert) else np.zeros((0, 2))
            ng, na = len(g_cls), len(a_cls)
            cost = np.linalg.norm(g_xy[:, None, :] - a_xy[None, :, :], axis=2) if (ng and na) else np.zeros((ng, na))
            legal = (
                np.asarray(g_cls, dtype=str)[:, None] == np.asarray(a_cls, dtype=str)[None, :]
                if (ng and na) else np.zeros((ng, na), dtype=bool)
            )
            p0, _ = fast_partial_assignment(g_xy, a_xy, legal, reject_sum)
            bset = set(p0)
            r_f2 = arm_fix20.step(time_us, cost, legal, bset, *keys)
            r_b = arm_b.step(time_us, cost, legal, bset, *keys)

            a_cal, trig, rc_info = rigid_consensus_calibrate(g_xy, a_xy, legal, {}, {}, reject_sum=reject_sum)
            if trig:
                cost_cal = np.linalg.norm(g_xy[:, None, :] - a_cal[None, :, :], axis=2)
                p_rc, _ = fast_partial_assignment(g_xy, a_cal, legal, reject_sum)
                rc_set = set(p_rc)
            else:
                cost_cal, rc_set = cost, bset
            r_st = arm_st.step(time_us, cost_cal, legal, rc_set, *keys)

            a_pm, used_pm, _ = pose_mem.step(time_us, g_xy, a_xy, legal, a_cal, trig, rc_info, reject_sum)
            if used_pm:
                cost_pm = np.linalg.norm(g_xy[:, None, :] - a_pm[None, :, :], axis=2)
                p_pm, _ = fast_partial_assignment(g_xy, a_pm, legal, reject_sum)
                pm_set = set(p_pm)
                if not trig:
                    pose_assists += 1
            else:
                cost_pm, pm_set = cost, bset
            r_stp = arm_stp.step(time_us, cost_pm, legal, pm_set, *keys)
            frame_lat_ms.append((time.perf_counter() - tf0) * 1000.0)

            for nm, robj in [('fixed_2.0', r_f2), ('budget_hist', r_b), ('budget_st_rc', r_st), ('budget_st_rc_plus', r_stp)]:
                lv = float(robj.loss)
                if lv > max_loss[nm]:
                    max_loss[nm] = lv
                if lv > eta + 1e-6:
                    over_eta[nm] += 1

            trajectory.append({
                'frame': idx,
                'fixed_2.0': round(float(r_f2.loss), 4),
                'budget_hist': round(float(r_b.loss), 4),
                'budget_st_rc': round(float(r_st.loss), 4),
                'budget_st_rc_plus': round(float(r_stp.loss), 4),
                'rc_triggered': bool(trig),
                'pose_mem_used': bool(used_pm),
            })

            preds = {
                'no_hist': bset, 'fixed_2.0': set(r_f2.pairs), 'budget_hist': set(r_b.pairs),
                'rc_re_plus': rc_set, 'budget_st_rc': set(r_st.pairs), 'budget_st_rc_plus': set(r_stp.pairs),
            }
            for m, ps in preds.items():
                tp = len(ps & true_edges)
                totals[m]['tp'] += tp
                totals[m]['fp'] += len(ps - true_edges)
                totals[m]['fn'] += n_gt - tp

        def fmt_m(c: Counter):
            tp, fp, fn = c['tp'], c['fp'], c['fn']
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': round(p, 5), 'recall': round(r, 5), 'f1': round(f1, 5)}

        total_ms = (time.perf_counter() - t0) * 1000.0
        arr = np.asarray(frame_lat_ms, dtype=np.float64)
        summary_m = {m: fmt_m(totals[m]) for m in methods}
        resp = {
            'dataset': dataset,
            'scene': scene,
            'n_frames': n_tok,
            'params': {'dataset': dataset, 'dx': dx, 'dy': dy, 'yaw_deg': yaw_deg, 'jitter_xy': jitter_xy, 'jitter_yaw': jitter_yaw, 'idswap_prob': idswap_prob, 'abrupt_switch': abrupt_switch, 'eta': eta, 'seed': seed},
            'methods': summary_m,
            'pose_assists': pose_assists,
            'max_loss_m': {k: round(v, 4) for k, v in max_loss.items()},
            'over_eta_frames': over_eta,
            'latency_ms': {
                'total_ms': round(total_ms, 2),
                'mean_per_frame': round(float(arr.mean()), 3),
                'p50_per_frame': round(float(np.percentile(arr, 50)), 3),
                'p95_per_frame': round(float(np.percentile(arr, 95)), 3),
                'p99_per_frame': round(float(np.percentile(arr, 99)), 3),
                'fps': round(n_tok / (total_ms / 1000.0), 2),
            },
            'trajectory': trajectory,
        }
        if log_db:
            run_id = self._log_run(
                'sequence', f'{dataset}:{scene}', resp['params'],
                {'no_hist_f1': summary_m['no_hist']['f1'], 'st_rc_f1': summary_m['budget_st_rc']['f1'], 'st_rc_plus_f1': summary_m['budget_st_rc_plus']['f1'], 'over_eta_stp': over_eta['budget_st_rc_plus']},
                total_ms,
            )
            resp['run_id'] = run_id
        return resp
