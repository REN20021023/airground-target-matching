#!/usr/bin/env python3
"""Extract 3 genuine same-frame multi-method BEV comparison cases (RC-Only / RANSAC-2Pt / VFM-RC)
on Griffin-25m heldout7 for upgraded Fig 3-7."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path('/root/rjy')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/tmp/rjy_work')
sys.path.insert(0, str(ROOT / 'vfm_exp'))

from experiments_real.ch4_budget_history.run_experiment import Config, load_inputs
from run_ch3_real_and_stress import perturb_aerial_centers
from run_ch3_rc_re_breakthrough import fast_partial_assignment, rigid_consensus_calibrate
from run_v5_ch3_ch4_calibrated_showdown import match_ransac_2pt_safegate, prepare_griffin25m_frames
from run_vfm_multitask_experiments import load_vfm_cache, match_vfm_rc_re_plus

cfg = Config()
order_ho, recs_ho, meta_ho, _ = load_inputs(ROOT, None)
ho_by_sc = prepare_griffin25m_frames(order_ho, recs_ho, meta_ho, cfg)
for sc, fl in ho_by_sc.items():
    for fr, tok in zip(fl, order_ho[sc]):
        fr['token'] = tok
ho_vfm = load_vfm_cache('heldout7')

c1, c2, c3 = [], [], []
for sc, fl in sorted(ho_by_sc.items()):
    for idx in range(0, len(fl), 2):
        fr = fl[idx]
        g_xy, a_raw = fr['g_centers'][:, :2], fr['a_centers']
        if len(g_xy) < 2 or len(a_raw) < 2:
            continue
        legal = np.asarray(fr['g_classes'], dtype=str)[:, None] == np.asarray(fr['a_classes'], dtype=str)[None, :]
        vfm = ho_vfm[fr['token']]
        te = fr['true_edges']

        # Row 1: Ordinary moderate drift (2.5m, 10°)
        if 5 <= len(te) <= 8 and len(c1) < 20:
            a_p2 = perturb_aerial_centers(a_raw, 2.0, 1.5, 10.0)[:, :2]
            a_rc, tr_rc, _ = rigid_consensus_calibrate(g_xy, a_p2, legal, {}, {}, reject_sum=4.0)
            a_rc = a_rc if tr_rc else a_p2
            p_rc = set(fast_partial_assignment(g_xy, a_rc, legal, 4.0)[0])
            p_rn = set(match_ransac_2pt_safegate(g_xy, a_p2, legal, reject_sum=4.0, seed=2026))
            p_vf, a_vf, _, _ = match_vfm_rc_re_plus(g_xy, a_p2, legal, vfm)
            p_vf = set(p_vf)
            if len(p_rc & te) >= 5 and len(p_vf - te) == 0:
                c1.append((len(p_vf & te), sc, idx, fr['token'], g_xy.tolist(), a_p2.tolist(), a_rc.tolist(), a_vf.tolist(), sorted(te), sorted(p_rc), sorted(p_rn), sorted(p_vf), fr['n_gt']))

        # Row 2 & Row 3: Severe drift (5.0m, 22°)
        a_p = perturb_aerial_centers(a_raw, 4.0, 3.0, 22.0)[:, :2]
        a_rc, tr_rc, _ = rigid_consensus_calibrate(g_xy, a_p, legal, {}, {}, reject_sum=4.0)
        a_rc = a_rc if tr_rc else a_p
        p_rc = set(fast_partial_assignment(g_xy, a_rc, legal, 4.0)[0])
        p_rn = set(match_ransac_2pt_safegate(g_xy, a_p, legal, reject_sum=4.0, seed=2026))
        p_vf, a_vf, _, _ = match_vfm_rc_re_plus(g_xy, a_p, legal, vfm)
        p_vf = set(p_vf)
        tp_rc, fp_rc = len(p_rc & te), len(p_rc - te)
        tp_vf, fp_vf = len(p_vf & te), len(p_vf - te)

        if tp_vf > tp_rc and fp_vf <= fp_rc and 3 <= len(te) <= 9:
            c2.append(((tp_vf - tp_rc) * 10 + tp_vf - fp_vf, sc, idx, fr['token'], g_xy.tolist(), a_p.tolist(), a_rc.tolist(), a_vf.tolist(), sorted(te), sorted(p_rc), sorted(p_rn), sorted(p_vf), fr['n_gt']))
        if (fp_vf > fp_rc and tp_vf <= tp_rc and 2 <= len(te) <= 6) or (len(te) <= 3 and tp_vf == 0 and len(te) >= 2):
            c3.append(((6 if fp_vf > fp_rc else 2) + len(te), sc, idx, fr['token'], g_xy.tolist(), a_p.tolist(), a_rc.tolist(), a_vf.tolist(), sorted(te), sorted(p_rc), sorted(p_rn), sorted(p_vf), fr['n_gt']))

c1.sort(key=lambda x: -x[0])
c2.sort(key=lambda x: -x[0])
c3.sort(key=lambda x: -x[0])
pack = lambda c: {
    'scene': c[1], 'frame_idx': c[2], 'token': c[3],
    'g_xy': c[4], 'a_drift': c[5], 'a_rc': c[6], 'a_vfm': c[7],
    'true_edges': c[8], 'p_rc': c[9], 'p_ransac': c[10], 'p_vfm': c[11], 'n_gt': c[12],
}
out = {'row1_ordinary': pack(c1[0]), 'row2_severe_vfm_gain': pack(c2[0]), 'row3_sparse_or_failure': pack(c3[0])}
Path('/tmp/fig3_7_real_cases.json').write_text(json.dumps(out, indent=2))
for k, c in out.items():
    te = set(map(tuple, c['true_edges']))
    rc, rn, vf = set(map(tuple, c['p_rc'])), set(map(tuple, c['p_ransac'])), set(map(tuple, c['p_vfm']))
    print(f'{k}: {c["scene"]} f={c["frame_idx"]} matchable={len(te)} n_gt={c["n_gt"]} | RC={len(rc&te)}/{len(rc-te)} | RN={len(rn&te)}/{len(rn-te)} | VFM={len(vf&te)}/{len(vf-te)}')
