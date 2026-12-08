#!/usr/bin/env python3
"""Chapter 5 Automated Prototype System Verification Suite (WuHao §5.5.3–5.5.4 style).

Starts AirGround-Align Studio on a local ephemeral port and runs 3 rigorous test groups:
  Test 1 (Analytical Rigid Accuracy & Pooled HTTP F1 Agreement):
    - 100 synthetic noise-free SE(2) rigid-transform recovery tests (exact <1e-10 m / <1e-10 deg)
    - Pooled 1,043-frame HTTP /api/run_sequence F1 agreement within 1e-6 tolerance vs frozen offline baselines
  Test 2 (5 Controlled Behavioral & Safe-Fallback Tests):
    - T2a: Extreme rigid pose drift (5.0 m, 22 deg) -> asserts Budget-ST-RC F1 gain > +40 pp over no_hist, 0 over-budget
    - T2b: Single-frame burst / transient jitter -> asserts Budget-ST-RC 0 over-budget frames and max_loss <= eta + 1e-6 m
    - T2c: Nominal p=0.50 candidate-pair ID-swap + drift -> asserts Budget-ST-RC Precision >= 92%, 0 over-budget
    - T2d: Ultra-sparse 1-object / empty-frame safe fallback -> asserts both not triggered and 1-object coords unchanged (np.allclose), zero crash
    - T2e: R6 abrupt pose switch (5m/22deg -> 0 -> -3m/+2.5m/-15deg) -> asserts ST+ >= RC, ST+ - no_hist > 20 pp, 0 over-budget (does not verify cache clear)
  Test 3 (Full 7-Scene 1,043-Frame HTTP End-to-End Throughput & Latency Capacity Test):
    - Exercises live HTTP POST /api/run_sequence across ALL 7 held-out scenes (1,043 frames)
    - Records per-scene and aggregate latency (mean/p50/p95/p99 ms/frame), FPS, and SQLite persistence audit.
"""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
from math import atan2, cos, degrees, radians, sin
from pathlib import Path
import sys
import threading
import time
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import AlignStudioEngine
from server import make_handler
from run_ch3_rc_re_breakthrough import apply_rigid_2d, fit_rigid_2d, rigid_consensus_calibrate


def http_json(url: str, payload: dict | None = None) -> dict:
    if payload is None:
        with urlopen(url, timeout=60) as resp:
            return json.loads(resp.read().decode('utf-8'))
    req = Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
    with urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode('utf-8'))


def test_1_analytical_rigid_accuracy() -> dict:
    rng = np.random.default_rng(2026)
    max_t_err, max_deg_err = 0.0, 0.0
    for _ in range(100):
        n = int(rng.integers(3, 15))
        src = rng.uniform(-60.0, 60.0, size=(n, 2))
        yaw_gt = float(rng.uniform(-30.0, 30.0))
        tx_gt, ty_gt = float(rng.uniform(-12.0, 12.0)), float(rng.uniform(-12.0, 12.0))
        rad = radians(yaw_gt)
        R_gt = np.array([[cos(rad), -sin(rad)], [sin(rad), cos(rad)]], dtype=np.float64)
        t_gt = np.array([tx_gt, ty_gt], dtype=np.float64)
        dst = apply_rigid_2d(src, R_gt, t_gt)
        R_est, t_est, th_est = fit_rigid_2d(src, dst)
        t_err = float(np.linalg.norm(t_est - t_gt))
        deg_err = abs(degrees(th_est) - yaw_gt)
        max_t_err = max(max_t_err, t_err)
        max_deg_err = max(max_deg_err, deg_err)
    return {
        'n_trials': 100,
        'max_translation_err_m': max_t_err,
        'max_yaw_err_deg': max_deg_err,
        'passed': (max_t_err < 1e-10 and max_deg_err < 1e-10),
    }


def main() -> None:
    db_file = Path('/tmp/rjy_work/studio_verify_runs.db')
    if db_file.exists():
        db_file.unlink()
    engine = AlignStudioEngine(db_path=db_file)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(engine))
    port = server.server_address[1]
    base = f'http://127.0.0.1:{port}'
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        health = http_json(f'{base}/api/health')
        scenes = [s['scene'] for s in http_json(f'{base}/api/scenes')['scenes']]

        # Test 1: Analytical Rigid Accuracy
        t1_rigid = test_1_analytical_rigid_accuracy()

        # Test 2: 5 Controlled Behavioral & Safe-Fallback Tests
        # T2a: Extreme drift (5.0m, 22 deg) on scene_26 (asserts Budget-ST-RC - no_hist > 0.40 & 0 over-budget)
        t2a_res = http_json(f'{base}/api/run_sequence', {'scene': 'scene_26', 'dx': 4.0, 'dy': 3.0, 'yaw_deg': 22.0, 'eta': 1.0})
        t2a = {
            'name': 'extreme_drift_5m_22deg',
            'no_hist_f1': t2a_res['methods']['no_hist']['f1'],
            'budget_st_rc_f1': t2a_res['methods']['budget_st_rc']['f1'],
            'gain_pp': round((t2a_res['methods']['budget_st_rc']['f1'] - t2a_res['methods']['no_hist']['f1']) * 100.0, 2),
            'over_eta': t2a_res['over_eta_frames']['budget_st_rc'],
            'passed': (t2a_res['methods']['budget_st_rc']['f1'] - t2a_res['methods']['no_hist']['f1'] > 0.40 and t2a_res['over_eta_frames']['budget_st_rc'] == 0),
        }

        # T2b: High transient jitter (1.5m, 6 deg) on scene_26
        t2b_res = http_json(f'{base}/api/run_sequence', {'scene': 'scene_26', 'jitter_xy': 1.5, 'jitter_yaw': 6.0, 'eta': 1.0, 'seed': 42})
        t2b = {
            'name': 'transient_jitter_budget_guard',
            'fixed_2_max_loss_m': t2b_res['max_loss_m']['fixed_2.0'],
            'fixed_2_over_eta': t2b_res['over_eta_frames']['fixed_2.0'],
            'budget_st_rc_max_loss_m': t2b_res['max_loss_m']['budget_st_rc'],
            'budget_st_rc_over_eta': t2b_res['over_eta_frames']['budget_st_rc'],
            'passed': (t2b_res['over_eta_frames']['budget_st_rc'] == 0 and t2b_res['max_loss_m']['budget_st_rc'] <= 1.0 + 1e-6),
        }

        # T2c: Heavy 50% local ID swap + drift on scene_26
        t2c_res = http_json(f'{base}/api/run_sequence', {'scene': 'scene_26', 'dx': 2.0, 'dy': 1.5, 'yaw_deg': 10.0, 'idswap_prob': 0.50, 'eta': 1.0, 'seed': 42})
        t2c = {
            'name': 'heavy_50pct_idswap_immunity',
            'precision': t2c_res['methods']['budget_st_rc']['precision'],
            'f1': t2c_res['methods']['budget_st_rc']['f1'],
            'over_eta': t2c_res['over_eta_frames']['budget_st_rc'],
            'passed': (t2c_res['methods']['budget_st_rc']['precision'] >= 0.92 and t2c_res['over_eta_frames']['budget_st_rc'] == 0),
        }

        # T2d: Ultra-sparse 1-object & empty fallback direct check
        g1 = np.array([[10.0, 20.0]])
        a1 = np.array([[14.0, 23.0]])
        cal1, trig1, info1 = rigid_consensus_calibrate(g1, a1, np.array([[True]]), {}, {})
        cal0, trig0, info0 = rigid_consensus_calibrate(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 0), dtype=bool), {}, {})
        t2d = {
            'name': 'sparse_empty_safe_fallback',
            'one_obj_triggered': bool(trig1),
            'one_obj_reason': info1.get('reason'),
            'empty_triggered': bool(trig0),
            'passed': (not trig1 and not trig0 and np.allclose(cal1, a1)),
        }

        # T2e: R6 abrupt pose switch (5m/22 deg -> 0m/0 deg -> -3m/+2.5m/-15 deg) F1 & budget behavioral check (legacy JSON key kept for compat)
        t2e_res = http_json(f'{base}/api/run_sequence', {'scene': 'scene_26', 'abrupt_switch': True, 'eta': 1.0, 'seed': 42})
        t2e = {
            'name': 'abrupt_pose_switch_auto_reset',
            'no_hist_f1': t2e_res['methods']['no_hist']['f1'],
            'rc_f1': t2e_res['methods']['rc_re_plus']['f1'],
            'budget_st_rc_plus_f1': t2e_res['methods']['budget_st_rc_plus']['f1'],
            'pose_assists': t2e_res['pose_assists'],
            'over_eta': t2e_res['over_eta_frames']['budget_st_rc_plus'],
            'passed': (
                t2e_res['methods']['budget_st_rc_plus']['f1'] >= t2e_res['methods']['rc_re_plus']['f1']
                and t2e_res['over_eta_frames']['budget_st_rc_plus'] == 0
                and t2e_res['methods']['budget_st_rc_plus']['f1'] - t2e_res['methods']['no_hist']['f1'] > 0.20
            ),
        }

        # Test 3: Full 7-Scene 1,043-Frame End-to-End HTTP Capacity & Parity Test (D2XL: 4.0, 3.0, 22 deg)
        per_scene_perf = []
        tot_tp_nh = tot_fp_nh = tot_fn_nh = 0
        tot_tp_rc = tot_fp_rc = tot_fn_rc = 0
        tot_tp_st = tot_fp_st = tot_fn_st = 0
        tot_tp_stp = tot_fp_stp = tot_fn_stp = 0
        tot_over_eta = 0
        tot_over_eta_stp = 0
        tot_pose_assists = 0
        tot_frames = 0
        t_cap0 = time.perf_counter()
        for sc in scenes:
            r = http_json(f'{base}/api/run_sequence', {'scene': sc, 'dx': 4.0, 'dy': 3.0, 'yaw_deg': 22.0, 'eta': 1.0, 'seed': 42})
            tot_frames += r['n_frames']
            tot_over_eta += r['over_eta_frames']['budget_st_rc']
            tot_over_eta_stp += r['over_eta_frames']['budget_st_rc_plus']
            tot_pose_assists += r['pose_assists']
            tot_tp_nh += r['methods']['no_hist']['tp']; tot_fp_nh += r['methods']['no_hist']['fp']; tot_fn_nh += r['methods']['no_hist']['fn']
            tot_tp_rc += r['methods']['rc_re_plus']['tp']; tot_fp_rc += r['methods']['rc_re_plus']['fp']; tot_fn_rc += r['methods']['rc_re_plus']['fn']
            tot_tp_st += r['methods']['budget_st_rc']['tp']; tot_fp_st += r['methods']['budget_st_rc']['fp']; tot_fn_st += r['methods']['budget_st_rc']['fn']
            tot_tp_stp += r['methods']['budget_st_rc_plus']['tp']; tot_fp_stp += r['methods']['budget_st_rc_plus']['fp']; tot_fn_stp += r['methods']['budget_st_rc_plus']['fn']
            per_scene_perf.append({
                'scene': sc,
                'n_frames': r['n_frames'],
                'total_ms': r['latency_ms']['total_ms'],
                'mean_ms': r['latency_ms']['mean_per_frame'],
                'p95_ms': r['latency_ms']['p95_per_frame'],
                'p99_ms': r['latency_ms']['p99_per_frame'],
                'fps': r['latency_ms']['fps'],
                'st_rc_f1': r['methods']['budget_st_rc']['f1'],
                'st_rc_plus_f1': r['methods']['budget_st_rc_plus']['f1'],
                'pose_assists': r['pose_assists'],
                'over_eta': r['over_eta_frames']['budget_st_rc_plus'],
            })
        wall_cap_s = time.perf_counter() - t_cap0

        f1_nh = 2 * tot_tp_nh / (2 * tot_tp_nh + tot_fp_nh + tot_fn_nh)
        f1_rc = 2 * tot_tp_rc / (2 * tot_tp_rc + tot_fp_rc + tot_fn_rc)
        f1_st = 2 * tot_tp_st / (2 * tot_tp_st + tot_fp_st + tot_fn_st)
        f1_stp = 2 * tot_tp_stp / (2 * tot_tp_stp + tot_fp_stp + tot_fn_stp)
        # Single-frame HTTP check (verifies new ransac_safegate baseline included!)
        sf_resp = http_json(f'{base}/api/run_frame', {'scene': 'scene_26', 'frame_idx': 133, 'dx': 4.0, 'dy': 3.0, 'yaw_deg': 22.0})
        datasets_resp = http_json(f'{base}/api/datasets')['datasets']

        # Test 4: Multi-Dataset Live HTTP Verification (Official Unseen val 10 scenes / 1,490 frames + V2U4Real 9 scenes / 2,474 frames)
        test_4_multi = {}
        for ds_id, exp_rc, exp_st, exp_stp in [
            ('griffin25m_unseen_val', 0.156658, 0.157864, 0.164894),
            ('v2u4real_val', 0.958709, 0.958096, 0.958106),
        ]:
            ds_scenes = [s['scene'] for s in http_json(f'{base}/api/scenes?dataset={ds_id}')['scenes']]
            t_ds0 = time.perf_counter()
            ds_frames = ds_over_st = ds_over_stp = ds_assists = 0
            c_rc, c_st, c_stp = [0, 0, 0], [0, 0, 0], [0, 0, 0]
            for sc in ds_scenes:
                r = http_json(f'{base}/api/run_sequence', {
                    'dataset': ds_id, 'scene': sc, 'dx': 4.0, 'dy': 3.0, 'yaw_deg': 22.0, 'eta': 1.0, 'seed': 42,
                })
                ds_frames += r['n_frames']
                ds_over_st += r['over_eta_frames']['budget_st_rc']
                ds_over_stp += r['over_eta_frames']['budget_st_rc_plus']
                ds_assists += r['pose_assists']
                for key, acc in [('rc_re_plus', c_rc), ('budget_st_rc', c_st), ('budget_st_rc_plus', c_stp)]:
                    acc[0] += r['methods'][key]['tp']
                    acc[1] += r['methods'][key]['fp']
                    acc[2] += r['methods'][key]['fn']
            ds_wall = time.perf_counter() - t_ds0
            def _f1(a):
                return 2 * a[0] / (2 * a[0] + a[1] + a[2]) if (2 * a[0] + a[1] + a[2]) else 0.0
            f1_ds_rc, f1_ds_st, f1_ds_stp = _f1(c_rc), _f1(c_st), _f1(c_stp)
            # Also check single-frame API on first scene of each extra dataset
            sf_ds = http_json(f'{base}/api/run_frame', {'dataset': ds_id, 'scene': ds_scenes[0], 'frame_idx': 10, 'dx': 4.0, 'dy': 3.0, 'yaw_deg': 22.0})
            test_4_multi[ds_id] = {
                'n_scenes': len(ds_scenes),
                'total_frames': ds_frames,
                'total_wall_s': round(ds_wall, 3),
                'aggregate_mean_ms': round(ds_wall * 1000.0 / ds_frames, 3),
                'aggregate_fps': round(ds_frames / ds_wall, 2),
                'http_rc_f1': round(f1_ds_rc, 6),
                'http_st_rc_f1': round(f1_ds_st, 6),
                'http_st_rc_plus_f1': round(f1_ds_stp, 6),
                'expected_rc_f1': exp_rc,
                'expected_st_rc_f1': exp_st,
                'expected_st_rc_plus_f1': exp_stp,
                'total_pose_assists': ds_assists,
                'total_over_eta_st': ds_over_st,
                'total_over_eta_stp': ds_over_stp,
                'has_ransac_safegate_baseline': ('ransac_safegate' in sf_ds['methods']),
                'passed': (
                    abs(f1_ds_rc - exp_rc) < 1e-6
                    and abs(f1_ds_st - exp_st) < 1e-6
                    and abs(f1_ds_stp - exp_stp) < 1e-6
                    and ds_over_st == 0
                    and ds_over_stp == 0
                    and ('ransac_safegate' in sf_ds['methods'])
                ),
            }

        runs_ledger = http_json(f'{base}/api/runs')['runs']

        report = {
            'health': health,
            'datasets_catalog': datasets_resp,
            'test_1_analytical_rigid': t1_rigid,
            'test_1_offline_bit_parity': {
                'n_frames': tot_frames,
                'http_no_hist_f1': round(f1_nh, 6),
                'http_rc_re_plus_f1': round(f1_rc, 6),
                'http_budget_st_rc_f1': round(f1_st, 6),
                'http_budget_st_rc_plus_f1': round(f1_stp, 6),
                'expected_rc_re_plus_f1': 0.635406,
                'expected_budget_st_rc_f1': 0.636320,
                'expected_budget_st_rc_plus_f1': 0.642041,
                'bit_exact_match': (
                    abs(f1_rc - 0.635406) < 1e-6
                    and abs(f1_st - 0.636320) < 1e-6
                    and abs(f1_stp - 0.642041) < 1e-6
                ),
            },
            'test_2_anomaly_interception': [t2a, t2b, t2c, t2d, t2e],
            'test_3_capacity_1043_frames': {
                'total_frames': tot_frames,
                'total_wall_s': round(wall_cap_s, 3),
                'aggregate_mean_ms': round(wall_cap_s * 1000.0 / tot_frames, 3),
                'aggregate_fps': round(tot_frames / wall_cap_s, 2),
                'total_over_eta_frames': tot_over_eta,
                'total_over_eta_frames_stp': tot_over_eta_stp,
                'total_pose_assists': tot_pose_assists,
                'per_scene': per_scene_perf,
            },
            'test_4_multidataset_http_verification': test_4_multi,
            'single_frame_sample_latency_ms': sf_resp['methods']['rc_re_plus']['latency_ms'],
            'single_frame_has_ransac_safegate': ('ransac_safegate' in sf_resp['methods']),
            'sqlite_persisted_runs': len(runs_ledger),
            'all_passed': (
                t1_rigid['passed']
                and abs(f1_rc - 0.635406) < 1e-6
                and abs(f1_st - 0.636320) < 1e-6
                and abs(f1_stp - 0.642041) < 1e-6
                and all(x['passed'] for x in (t2a, t2b, t2c, t2d, t2e))
                and all(v['passed'] for v in test_4_multi.values())
                and tot_over_eta == 0
                and tot_over_eta_stp == 0
                and ('ransac_safegate' in sf_resp['methods'])
                and len(runs_ledger) >= 30
            ),
        }
        out_path = Path('/tmp/rjy_work/ch5_system_verification_v6.json')
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    main()
