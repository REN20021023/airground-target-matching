#!/usr/bin/env python3
"""Griffin 25m chronological three-arm experiment, using saved detector boxes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from math import exp, isfinite
from pathlib import Path
import platform
import statistics

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DATA = Path('datasets/griffin_50scenes_25m')
LEGACY = Path('runs/TopologyRelations/PersonTopology_MAVREC')
RECORDS = LEGACY / 'module1_method_agent/predicted_box_protocol_20260711/predicted_box_protocol_full_filtered.jsonl'
OFFICIAL_SPLIT = LEGACY / 'official_repro/repos/Griffin_official_api_snapshot/data/split_datas/griffin_50scenes_25m.json'
# Frozen test scenes of the existing 25m predicted-box protocol, not official detector val.
TEST_SCENES = {
    'scene_2': 'Town03-002', 'scene_15': 'Town06-002', 'scene_26': 'Town07-001',
    'scene_27': 'Town07-002', 'scene_29': 'Town07-007', 'scene_38': 'Town10HD-004',
    'scene_42': 'Town10HD-010',
}
SIDES = {'ground': ('vehicle-side', 'CAM_FRONT'), 'aerial': ('drone-side', 'CAM_BOTTOM')}
ARMS = ('no_hist', 'fixed_hist', 'budget_hist')
CONTRASTS = (('no_hist', 'fixed_hist'), ('no_hist', 'budget_hist'), ('fixed_hist', 'budget_hist'))
CHANGE_FIELDS = ('added_true', 'removed_false', 'added_false', 'removed_true')
PERIOD_US = 100_000
TOL = 1e-9


@dataclass(frozen=True)
class Config:
    # Cost and support scale: world BEV metres. Time parameters: seconds.
    reject_ground_m: float = 2.
    reject_aerial_m: float = 2.
    lambda_max: float = 2.
    eta: float = .5
    tmax: float = 1.
    tau: float = .5
    delta: float = .5
    kappa: float = 1.
    track_max_gap_s: float = .5
    track_base_m: float = 1.5
    track_gap_speed_mps: float = 8.
    eval_bev_iou: float = .3
    adjacency_lag_frames: int = 10


def partial_assignment(cost, legal, reject_g, reject_a):
    """One dummy per real endpoint on each side; unavailable edges cost +inf."""
    cost = np.asarray(cost, dtype=np.float64)
    ng, na = cost.shape
    if not ng or not na:
        return set()
    ag = np.full((ng + na, ng + na), np.inf, dtype=np.float64)
    # Exactly zero savings can be represented by rejecting both endpoints.
    ag[:ng, :na] = np.where(legal & (cost < reject_g + reject_a), cost, np.inf)
    g, a = np.arange(ng), np.arange(na)
    ag[g, na + g] = reject_g
    ag[ng + a, a] = reject_a
    ag[ng:, na:] = 0.
    rows, cols = linear_sum_assignment(ag)
    return {(int(i), int(j)) for i, j in zip(rows, cols) if i < ng and j < na}


def rectangles(boxes):
    """Offset CCW rectangles in legacy mmdet3d LiDAR (w,l,h,clockwise yaw)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * boxes[:, None, 3:5]
    c, s = np.cos(boxes[:, 6, None]), np.sin(boxes[:, 6, None])
    x, y = corners[:, :, 0], corners[:, :, 1]
    return np.stack((c * x + s * y, -s * x + c * y), axis=2) + boxes[:, None, :2]


def signed_area(points):
    if len(points) < 3:
        return 0.
    x, y = points[0]
    return .5 * sum((a[0] - x) * (b[1] - y) - (a[1] - y) * (b[0] - x)
                    for a, b in zip(points[1:-1], points[2:]))


def bev_iou(a, b):
    if np.any(a.max(axis=0) <= b.min(axis=0)) or np.any(b.max(axis=0) <= a.min(axis=0)):
        return 0.
    a, b = a.tolist(), b.tolist()
    area_a, area_b = signed_area(a), signed_area(b)
    if area_a <= 0 or area_b <= 0:
        return 0.
    overlap = a
    for (x, y), (u, v) in zip(b, b[1:] + b[:1]):
        if not overlap:
            return 0.
        def side(p):
            return (u - x) * (p[1] - y) - (v - y) * (p[0] - x)
        src, overlap = overlap, []
        prev, prev_d = src[-1], side(src[-1])
        for point in src:
            d = side(point)
            if (d >= 0) != (prev_d >= 0):
                f = prev_d / (prev_d - d)
                overlap.append([prev[0] + f * (point[0] - prev[0]), prev[1] + f * (point[1] - prev[1])])
            if d >= 0:
                overlap.append(point)
            prev, prev_d = point, d
    inter = min(area_a, area_b, max(0., signed_area(overlap)))
    return inter / (area_a + area_b - inter)


class Detections:
    def __init__(self, classes, ids, boxes, rot, translation):
        self.classes, self.ids = classes, ids
        self.boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
        self.local_polys = rectangles(self.boxes)
        center = self.boxes[:, :3].copy()
        center[:, 2] += .5 * self.boxes[:, 5]  # detection tensor uses bottom-centre z
        self.centers = center @ rot.T + translation
        self.footprints = (self.local_polys - self.boxes[:, None, :2]) @ rot[:2, :2].T
        if np.linalg.det(rot[:2, :2]) < 0:
            self.footprints = self.footprints[:, ::-1]


@dataclass
class Track:
    label: str
    center: np.ndarray
    footprint: np.ndarray
    velocity: np.ndarray
    time_us: int


class Tracker:
    """No cross-view state or annotation input. One object per side and scene."""
    def __init__(self, namespace, cfg):
        self.namespace, self.cfg = namespace, cfg
        self.live = {}
        self.next_serial = 0
        self.last_time_us = None

    def update(self, obs, time_us):
        if self.last_time_us is not None and time_us <= self.last_time_us:
            raise ValueError('tracker timestamps must increase within scene')
        self.last_time_us = time_us
        self.live = {k: v for k, v in self.live.items()
                     if time_us - v.time_us <= round(self.cfg.track_max_gap_s * 1e6)}
        keys = list(self.live)
        cost = np.zeros((len(keys), len(obs.ids)), dtype=np.float64)
        legal = np.zeros(cost.shape, dtype=bool)
        for i, k in enumerate(keys):
            tr = self.live[k]
            dt = (time_us - tr.time_us) / 1e6
            center = tr.center + dt * tr.velocity
            gate = self.cfg.track_base_m + self.cfg.track_gap_speed_mps * dt
            dist = np.linalg.norm(obs.centers - center, axis=1)
            for j in np.flatnonzero((dist < gate) & (np.asarray(obs.classes, dtype=str) == tr.label)):
                iou = bev_iou(tr.footprint + center[:2], obs.footprints[j] + obs.centers[j, :2])
                cost[i, j] = .6 * dist[j] / gate + .4 * (1. - iou)
                legal[i, j] = True
        assigned = {j: keys[i] for i, j in partial_assignment(cost, legal, .5, .5)}
        for j, (label, xyz, footprint) in enumerate(zip(obs.classes, obs.centers, obs.footprints)):
            k = assigned.get(j)
            if k is None:
                k = f'{self.namespace}/pred/{self.next_serial}'
                self.next_serial += 1
                assigned[j] = k
                v = np.zeros(3)
            else:
                tr = self.live[k]
                v = (xyz - tr.center) / ((time_us - tr.time_us) / 1e6)
            self.live[k] = Track(label, xyz, footprint, v, time_us)
        return tuple(assigned[j] for j in range(len(obs.ids)))


@dataclass(frozen=True)
class Record:
    q: float
    time_us: int
    edge: tuple[int, int]


@dataclass(frozen=True)
class ReadSupport:
    support: float
    written_us: int
    origin_edge: tuple[int, int]


@dataclass
class Step:
    pairs: set
    loss: float = 0.
    weight: float = 0.
    u: float = 0.
    r0: float = 0.
    available: float = 0.
    activated: bool = False
    reads: dict = field(default_factory=dict)
    refreshes: set = field(default_factory=set)
    paused: int = 0
    expired: int = 0


class HistoryArm:
    def __init__(self, mode, cfg):
        if mode not in ARMS[1:]:
            raise ValueError('only the two history arms have state')
        self.mode, self.cfg = mode, cfg
        self.records = {}
        self.last_time_us = None

    def step(self, time_us, cost, legal, x0, g_keys, a_keys):
        if self.last_time_us is not None and time_us <= self.last_time_us:
            raise ValueError('history timestamps must increase within scene')
        cfg = self.cfg
        dg, da = cfg.reject_ground_m, cfg.reject_aerial_m
        gain = dg + da - cost
        old = {k: h for k, h in self.records.items() if time_us - h.time_us <= round(cfg.tmax * 1e6)}
        g_at = {k: i for i, k in enumerate(g_keys) if k is not None}
        a_at = {k: i for i, k in enumerate(a_keys) if k is not None}
        r = np.zeros(cost.shape, dtype=np.float64)
        reads, paused = {}, 0
        for (g, a), h in old.items():
            if g not in g_at or a not in a_at:
                continue
            edge = (g_at[g], a_at[a])
            if not legal[edge]:
                continue
            if gain[edge] < -cfg.delta:
                paused += 1
                continue
            value = h.q * exp(-(time_us - h.time_us) / (1e6 * cfg.tau))
            if value > 0:
                r[edge] = value
                reads[edge] = ReadSupport(value, h.time_us, h.edge)
        u = sum(v.support for v in reads.values())
        r0 = sum(v.support for e, v in reads.items() if e in x0)
        available = sum(v.support for e, v in reads.items() if e not in x0)  # U - R(X0)
        w = cfg.lambda_max
        if self.mode == 'budget_hist' and available > 0:
            w = min(w, cfg.eta / available)
        final = partial_assignment(cost - w * r, legal, dg, da) if w and reads else x0
        loss = sum(gain[e] for e in sorted(x0 - final)) - sum(gain[e] for e in sorted(final - x0))
        if abs(loss) <= TOL:
            loss = 0.
        writes, refreshes = {}, set()
        for i, j in sorted(final & x0):
            if g_keys[i] is None or a_keys[j] is None:
                continue
            row, col = legal[i].copy(), legal[:, j].copy()
            row[j] = col[i] = False
            competition = max(0., np.max(gain[i, row], initial=0.), np.max(gain[col, j], initial=0.))
            margin = gain[i, j] - competition
            if margin > 0:
                writes[g_keys[i], a_keys[j]] = Record(min(1., float(margin / cfg.kappa)), time_us, (i, j))
                refreshes.add((i, j))
        g_write, a_write = {k[0] for k in writes}, {k[1] for k in writes}
        expired = len(self.records) - len(old)
        self.records = {k: h for k, h in old.items() if k[0] not in g_write and k[1] not in a_write}
        self.records.update(writes)
        self.last_time_us = time_us
        return Step(final, float(loss), w, u, r0, available, w < cfg.lambda_max, reads, refreshes, paused, expired)


def side_links(obs, gt_classes, gt_boxes, gt_ids, threshold):
    """Same-class oriented IoU threshold first, then maximize link count and IoU."""
    n, m = len(obs.ids), len(gt_ids)
    cost = np.zeros((n, m), dtype=np.float64)
    legal = np.zeros((n, m), dtype=bool)
    gt_polys = rectangles(gt_boxes)
    for i, k in enumerate(obs.classes):
        for j, label in enumerate(gt_classes):
            if k != label:
                continue
            iou = bev_iou(obs.local_polys[i], gt_polys[j])
            if iou >= threshold:
                legal[i, j] = True
                cost[i, j] = -(min(n, m) + 1 + iou)
    pairs = dict(partial_assignment(cost, legal, 0., 0.))
    return tuple(gt_ids[pairs[i]] if i in pairs else None for i in range(n))


def evaluation_edges(g, a, shared):
    a_at = {gid: j for j, gid in enumerate(a) if gid in shared}
    return {(i, a_at[gid]) for i, gid in enumerate(g) if gid in a_at}


def edge_counts(pairs, true_edges, n_gt):
    tp = len(pairs & true_edges)
    return tp, len(pairs) - tp, n_gt - tp


def edge_changes(ref, new, true_edges):
    added, removed = new - ref, ref - new
    return len(added & true_edges), len(removed - true_edges), len(added - true_edges), len(removed & true_edges)


def adjacency_change(old, new):
    ids = sorted(old.keys() & new.keys())
    n = len(ids)
    if n < 4:
        return None, 'fewer_than_4_common_objects', n
    def neighbors(source):
        pts = np.asarray([source[i] for i in ids], dtype=np.float64)
        dist = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
        np.fill_diagonal(dist, np.inf)
        j = np.argsort(dist, axis=1)
        idx = np.arange(n)
        if np.any(np.abs(dist[idx, j[:, 1]] - dist[idx, j[:, 2]]) <= TOL):
            return None
        return {(i, int(k)) for i in range(n) for k in j[i, :2]}
    e0, e1 = neighbors(old), neighbors(new)
    if e0 is None or e1 is None:
        return None, 'tied_at_2nn_cutoff', n
    return len(e0 ^ e1) / len(e0 | e1), None, n


class Inputs:
    def __init__(self, root):
        self.root = root
        self.hashes = {}

    def read(self, path):
        raw = (self.root / path).read_bytes()
        self.hashes[str(path)] = sha256(raw).hexdigest()
        return raw

    def data(self, path):
        return json.loads(self.read(path))


def load_side(inputs, side_dir, channel, selected):
    path = DATA / 'griffin-nuscenes' / side_dir / 'v1.0-trainval'
    native_path = DATA / 'griffin-release' / side_dir / 'scene_infos.json'
    def tab(name):
        return inputs.data(path / f'{name}.json')
    samples = {x['token']: x for x in tab('sample')}
    scenes = {x['token']: x for x in tab('scene')}
    native = {x['name']: x['info']['frames'] for x in inputs.data(native_path)}
    sensors = {x['token']: x['channel'] for x in tab('sensor')}
    cal = {x['token']: x for x in tab('calibrated_sensor')}
    pose = {x['token']: x for x in tab('ego_pose')}
    tokens = {t for t, x in samples.items() if x['scene_token'] in selected}
    anchors, transforms, gt = {}, {}, defaultdict(dict)
    for row in tab('sample_data'):
        t = row['sample_token']
        if t not in tokens or not row['is_key_frame']:
            continue
        cs = cal[row['calibrated_sensor_token']]
        ch = sensors[cs['sensor_token']]
        if ch not in ('LIDAR_TOP', channel):
            continue
        if row['timestamp'] != samples[t]['timestamp']:
            raise ValueError(f'{side_dir}: sample timestamp mismatch at {t}/{ch}')
        if ch == channel:
            f = Path(row['filename'])
            if t in anchors or f.parent.name != channel or len(f.stem) != 6 or not f.stem.isdigit():
                raise ValueError(f'{side_dir}: invalid mapping at {t}/{ch}')
            anchors[t] = f.stem
            continue
        e = pose[row['ego_pose_token']]
        if t in transforms or e['timestamp'] != row['timestamp']:
            raise ValueError(f'{side_dir}: invalid LiDAR pose at {t}')
        rc, re = [Rotation.from_quat(np.roll(v['rotation'], -1)).as_matrix() for v in (cs, e)]
        transforms[t] = (re @ rc, re @ cs['translation'] + e['translation'])
    for ann in tab('sample_annotation'):
        t = ann['sample_token']
        if t in tokens:
            gid = ann['instance_token']
            if gid in gt[t]:
                raise ValueError(f'{side_dir}: duplicate annotation identity {t}/{gid}')
            gt[t][gid] = ann
    if set(anchors) != tokens or set(transforms) != tokens:
        raise ValueError(f'{side_dir}: missing pose or native frame mapping')
    for sc in selected:
        info = scenes[sc]
        name = TEST_SCENES[sc]
        ordered = sorted((samples[t] for t in tokens if samples[t]['scene_token'] == sc), key=lambda s: s['timestamp'])
        seq = [s['token'] for s in ordered]
        if (info['name'].split('-', 2)[-1] != name or len(seq) != info['nbr_samples']
                or (seq[0], seq[-1]) != (info['first_sample_token'], info['last_sample_token'])
                or [anchors[t] for t in seq] != native[name]):
            raise ValueError(f'{side_dir}: converted and native frames disagree for {sc}')
        for i, row in enumerate(ordered):
            if row['prev'] != (seq[i - 1] if i else '') or row['next'] != (seq[i + 1] if i + 1 < len(seq) else ''):
                raise ValueError(f'{side_dir}: broken prev/next chain for {sc}')
            if i and row['timestamp'] - ordered[i - 1]['timestamp'] != PERIOD_US:
                raise ValueError(f'{side_dir}: frame gap for {sc} at {row["token"]}')
    return samples, scenes, anchors, transforms, gt, native


def load_inputs(root, scene):
    inputs = Inputs(root)
    selected = TEST_SCENES if scene is None else {k: v for k, v in TEST_SCENES.items() if scene in (k, v)}
    g_meta, a_meta = [load_side(inputs, d, ch, selected) for d, ch in SIDES.values()]
    samples, scenes, anchors, _, _, native = g_meta
    if a_meta[0] != samples or a_meta[1] != scenes or a_meta[2] != anchors or a_meta[5] != native:
        raise ValueError('ground and aerial timelines differ')
    cohort = {t for t, s in samples.items() if s['scene_token'] in TEST_SCENES}
    chosen = {t for t, s in samples.items() if s['scene_token'] in selected}
    if not cohort or not chosen:
        raise ValueError('empty test timeline')
    split = inputs.data(OFFICIAL_SPLIT)['batch_split']
    val_scenes = {s['token'] for s in scenes.values() if s['name'] in split['val']}
    official_val_tokens = {t for t, s in samples.items() if s['scene_token'] in val_scenes}
    idx, seen, counts = {}, set(), Counter()
    cache_path = root / RECORDS
    digest = sha256()
    with cache_path.open('rb') as fp:
        for line in fp:
            digest.update(line)
            record = json.loads(line)
            t = record['sample_token']
            if t in seen or samples[t]['scene_token'] != record['scene_token']:
                raise ValueError(f'duplicate or misaligned detector sample {t}')
            seen.add(t)
            part = record['split']
            if (part == 'test') != (t in cohort):
                raise ValueError(f'detector split inconsistent with the frozen test scenes: {t}')
            counts[part] += 1
            if t in chosen:
                idx[t] = record
    inputs.hashes[str(RECORDS)] = digest.hexdigest()
    if cohort - seen:
        raise ValueError(f'{len(cohort - seen)} fixed test frames have no saved detector outputs; no full-cohort result')
    coverage = {
        'scope': 'complete_predicted_box_test' if scene is None else 'one_scene_smoke',
        'native_scenes': len(native), 'native_frames': sum(map(len, native.values())),
        'cache_frames_by_split': dict(counts),
        'test_scenes': TEST_SCENES, 'test_frames_expected': len(cohort), 'test_frames_cached': len(cohort & seen),
        'selected_frames': len(chosen), 'selected_scenes': selected,
        'official_val_scenes': len(val_scenes), 'official_val_frames': len(official_val_tokens),
        'official_val_cached_frames': len(official_val_tokens & seen),
        'input_sha256': inputs.hashes,
    }
    return cov_order(chosen, samples, selected), idx, (g_meta, a_meta), coverage


def cov_order(chosen, samples, selected):
    return {s: sorted((t for t in chosen if samples[t]['scene_token'] == s), key=lambda t: samples[t]['timestamp'])
            for s in selected}


def detections(record, side, transform):
    t = record['sample_token']
    targets = record[side]['targets']
    ids = tuple(x['det_local_id'] for x in targets)
    if ids != tuple(f'{side}:{t}:{j}' for j in range(len(targets))):
        raise ValueError(f'{side}/{t}: unexpected detector endpoint ordering')
    labels = tuple(x['class'] for x in targets)
    boxes = np.asarray([x['box7'] for x in targets], dtype=np.float64).reshape(-1, 7)
    if not np.isfinite(boxes).all() or np.any(boxes[:, 3:6] <= 0):
        raise ValueError(f'{side}/{t}: nonfinite or nonpositive box')
    return Detections(labels, ids, boxes, *transform)


def reference_side(record, side, gt, transform, obs, cfg):
    ref = record['gt_eval_only']
    ids = ref[f'{side}_ids']
    labels = ref[f'{side}_classes']
    boxes = np.asarray(ref[f'{side}_boxes'], dtype=np.float64).reshape(-1, 7)
    if len(ids) != len(gt) or set(ids) != gt.keys() or len(labels) != len(ids) or len(boxes) != len(ids):
        raise ValueError(f'{side}/{record["sample_token"]}: exported GT does not cover complete source identities')
    if (any(not gid or gt[gid]['category_token'] != f'category_{label}' for gid, label in zip(ids, labels))
            or not np.isfinite(boxes).all() or np.any(boxes[:, 3:6] <= 0)):
        raise ValueError(f'{side}/{record["sample_token"]}: invalid GT class or boxes')
    rot, position = transform
    world = boxes[:, :3] @ rot.T + position
    locations = np.asarray([gt[i]['translation'] for i in ids], dtype=np.float64).reshape(-1, 3)
    if not np.allclose(world, locations, rtol=0., atol=1e-6):
        raise ValueError(f'{side}/{record["sample_token"]}: GT export and pose do not agree')
    return side_links(obs, labels, boxes, ids, cfg.eval_bev_iou)


def current_graph(ground, aerial):
    cost = np.linalg.norm(ground.centers[:, None, :2] - aerial.centers[None, :, :2], axis=2)
    legal = np.asarray(ground.classes, dtype=str)[:, None] == np.asarray(aerial.classes, dtype=str)[None, :]
    return cost, legal


def summarize_step(step, counts):
    return dict(zip(('tp', 'fp', 'fn'), counts), pairs=sorted(step.pairs), objective_loss_m=step.loss,
                weight_m=step.weight, U=step.u, R_x0=step.r0, A=step.available, budget_activated=step.activated,
                paused_conflict_records=step.paused, expired_records=step.expired, refresh_edges=sorted(step.refreshes),
                support=[{'edge': e, **asdict(v)} for e, v in sorted(step.reads.items())])


def run_scene(scene, tokens, records, meta, cfg, key_mode):
    trackers = [Tracker(f'{scene}/{s}', cfg) for s in SIDES] if key_mode == 'pred' else []
    history = [HistoryArm(arm, cfg) for arm in ARMS[1:]]
    rows, shared_centers = [], []
    for t in tokens:
        record = records[t]
        time_us = meta[0][0][t]['timestamp']
        transforms = [side[3][t] for side in meta]
        obs = [detections(record, s, tf) for s, tf in zip(SIDES, transforms)]
        gt = [side[4].get(t, {}) for side in meta]
        def links():
            return [reference_side(record, s, a, tf, o, cfg)
                    for s, a, tf, o in zip(SIDES, gt, transforms, obs)]
        if key_mode == 'pred':
            keys = [tracker.update(o, time_us) for tracker, o in zip(trackers, obs)]
        else:
            link = links()
            keys = [tuple(f'{scene}/{s}/oracle/{gid}' if gid is not None else None for gid in ss)
                    for s, ss in zip(SIDES, link)]
        cost, legal = current_graph(*obs)
        x0 = partial_assignment(cost, legal, cfg.reject_ground_m, cfg.reject_aerial_m)
        steps = dict(zip(ARMS, [Step(x0), *(arm.step(time_us, cost, legal, x0, *keys) for arm in history)]))
        if key_mode == 'pred':
            link = links()  # not available to the prediction tracker, graph, or any decoder
        shared = set(gt[0]) & set(gt[1])
        true_edges = evaluation_edges(*link, shared)
        current = {gid: gt[0][gid]['translation'] for gid in shared}
        lag = cfg.adjacency_lag_frames
        rho, reason, common = adjacency_change(shared_centers[-lag], current) if len(shared_centers) >= lag else (None, 'no_earlier_frame_in_scene', None)
        shared_centers.append(current)
        arms = {k: summarize_step(v, edge_counts(v.pairs, true_edges, len(shared))) for k, v in steps.items()}
        contrasts = {f'{new}_vs_{ref}': dict(zip(CHANGE_FIELDS, edge_changes(steps[ref].pairs, steps[new].pairs, true_edges)))
                     for ref, new in CONTRASTS}
        targets = {s: [{'det_id': det_id, 'class': cl, 'world_center_m': xyz.tolist(), 'key': k, 'evaluation_id': gid}
                       for det_id, cl, xyz, k, gid in zip(o.ids, o.classes, o.centers, side_keys, side_link)]
                   for s, o, side_keys, side_link in zip(SIDES, obs, keys, link)}
        rows.append({
            'scene_token': scene, 'native_scene': TEST_SCENES[scene], 'native_frame': meta[0][2][t],
            'sample_token': t, 'timestamp_us': time_us, 'n_shared_gt': len(shared),
            'shared_gt_ids': sorted(shared), 'correct_detected_edges': sorted(true_edges),
            'rho': rho, 'rho_undefined_reason': reason, 'rho_common_ids_count': common,
            'legal_edges': int(legal.sum()), 'targets': targets, 'arms': arms, 'contrasts': contrasts,
        })
    return rows


def metrics(rows, arm, eta):
    steps = [r['arms'][arm] for r in rows]
    n = len(rows)
    tp, fp, fn = (sum(v[k] for v in steps) for k in ('tp', 'fp', 'fn'))
    losses = [v['objective_loss_m'] for v in steps]
    active = sum(v['budget_activated'] for v in steps) if arm == 'budget_hist' else None
    return {
        'frames': n, 'tp': tp, 'fp': fp, 'fn': fn, 'gt_shared': tp + fn,
        'precision': tp / (tp + fp) if tp + fp else None,
        'recall': tp / (tp + fn) if tp + fn else None,
        'micro_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        'mean_current_loss_m': statistics.fmean(losses) if n else None,
        'max_current_loss_m': max(losses) if n else None,
        'changed_frames_vs_no_hist': sum(v['pairs'] != r['arms']['no_hist']['pairs'] for r, v in zip(rows, steps)),
        'positive_off_base_support_frames': sum(v['A'] > 0 for v in steps),
        'budget_activated_frames': active,
        'budget_activation_rate': active / n if active is not None and n else None,
        'loss_above_eta_plus_1e_9_frames': sum(v > eta + TOL for v in losses),
    }


def summarize(rows, cfg):
    arms = {a: metrics(rows, a, cfg.eta) for a in ARMS}
    changes = {}
    for ref, alt in CONTRASTS:
        name = f'{alt}_vs_{ref}'
        change = {k: sum(r['contrasts'][name][k] for r in rows) for k in CHANGE_FIELDS}
        base, new = arms[ref]['micro_f1'], arms[alt]['micro_f1']
        changes[name] = dict(change, corrected=change['added_true'] + change['removed_false'],
                             worsened=change['added_false'] + change['removed_true'],
                             delta_micro_f1=None if base is None or new is None else new - base)
    return {'arms': arms, 'contrasts': changes}


def propagation_cases(scenes, limit=5):
    """Select genuine prior false-refresh chains, not all fixed/budget differences."""
    count, strict = 0, 0
    examples, used = [], set()
    for rows in scenes.values():
        time_at = {r['timestamp_us']: i for i, r in enumerate(rows)}
        for i, r in enumerate(rows):
            n, f, b = (r['arms'][a] for a in ARMS)
            false_only = set(f['pairs']) - set(n['pairs']) - set(b['pairs']) - set(r['correct_detected_edges'])
            sf = {v['edge']: v for v in f['support']}
            sb = {v['edge']: v for v in b['support']}
            count += len(false_only & sf.keys())
            if (not b['budget_activated'] or b['fp'] + b['fn'] >= f['fp'] + f['fn']
                    or sf.keys() != sb.keys() or any(sf[e]['support'] != sb[e]['support'] for e in sf)):
                continue
            for edge in sorted(false_only & sf.keys()):
                h = sf[edge]
                start_idx = time_at[h['written_us']]
                start = rows[start_idx]
                if h['origin_edge'] in start['correct_detected_edges']:
                    continue
                strict += 1
                chain = (r['scene_token'], start_idx, h['origin_edge'])
                if chain not in used and len(examples) < limit:
                    examples.append({'scene': r['native_scene'], 'source_sample': start['sample_token'],
                                     'source_false_edge': h['origin_edge'], 'target_sample': r['sample_token'],
                                     'target_false_edge': edge, 'frames': rows[max(start_idx - 2, 0):i + 3]})
                used.add(chain)
    return {'supported_false_edges_in_fixed_not_in_base_or_budget': count,
            'strict_events': strict, 'distinct_qualifying_chains': len(used),
            'exported': len(examples), 'cases': examples}


def render(summary, cases):
    cov, g = summary['coverage'], summary['geometry_and_evaluation']
    text = [f'# Griffin 25m 第4章三臂闭环：`{summary["key_mode"]}`', '',
            f'- 范围：`{cov["scope"]}`，{len(cov["selected_scenes"])} 场景／{cov["selected_frames"]} 帧对。'
            f'本预测框协议完整测试覆盖 {cov["test_frames_cached"]}/{cov["test_frames_expected"]} 帧对。',
            f'- 原生可见档案：{cov["native_scenes"]} 场景／{cov["native_frames"]} 帧对；'
            f'原始官方验证划分在本缓存中覆盖 {cov["official_val_cached_frames"]}/{cov["official_val_frames"]} 帧对，未在官方验证划分上评分。',
            f'- 预测框数：地面 {summary["detections"]["ground"]}、空中 {summary["detections"]["aerial"]}。'
            '保留完整共享标注分母，包括没有可用检测链接的真值对。',
            '- 现有相机检测输出 + 双侧姿态；当前代价为共用世界平面上的同类中心距离，不是学习配对打分。',
            f'- {g["keys"]} `no_hist` 不读取跨侧历史；不能据此推断现有检测前端无时序输入。',
            f'- 结构分桶：{summary["config"]["adjacency_lag_frames"]} 帧间隔的有向 2 近邻 Jaccard 变化；'
            f'有效值中位数 `{summary["adjacency_median"]}`，等于中位数归低变化，未定义单报并保留在总体。',
            f'- 冻结参数：`{json.dumps(summary["config"], ensure_ascii=False)}`。', '']
    def fmt(x):
        return '—' if x is None else f'{x:.6f}'
    for b, title in [('all', '总体'), ('low', '低变化'), ('high', '高变化'), ('undefined', '未定义')]:
        block = summary['strata'][b]
        text += [f'## {title}（{block["arms"]["no_hist"]["frames"]} 帧对）', '',
                 '| 方法 | TP | FP | FN | 完整GT | Precision | Recall | micro F1 | 平均当前损失（m） | 预算激活率 |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a, v in block['arms'].items():
            text.append(f'| `{a}` | {v["tp"]} | {v["fp"]} | {v["fn"]} | {v["gt_shared"]} | {fmt(v["precision"])} | {fmt(v["recall"])} | {fmt(v["micro_f1"])} | {fmt(v["mean_current_loss_m"])} | {fmt(v["budget_activation_rate"])} |')
        text += ['', '| 对照（相对基准） | 改对边数 | 改错边数 | Δmicro F1 |', '|---|---:|---:|---:|']
        for c, v in block['contrasts'].items():
            text.append(f'| `{c}` | {v["corrected"]} | {v["worsened"]} | {fmt(v["delta_micro_f1"])} |')
        text += ['']
    bv = summary['strata']['all']['arms']['budget_hist']
    text += ['改对 = 新增真边 + 移除假边；改错 = 新增假边 + 移除真边。先加计数再算比值。',
             f'预算下调 {bv["budget_activated_frames"]}/{bv["frames"]} 帧；'
             f'实际最大当前损失 {fmt(bv["max_current_loss_m"])} m，超过 η + 1e−9 的帧数为 {bv["loss_above_eta_plus_1e_9_frames"]}。',
             f'固定臂带历史支持、无历史与预算均未选中的假边共 {cases["supported_false_edges_in_fixed_not_in_base_or_budget"]} 个帧-边。'
             f'同时满足严格传播和抑制条件的独立链 {cases["distinct_qualifying_chains"]} 条，导出 {cases["exported"]} 条。',
             '', '## 运行实际读取的文件', '']
    text.extend(f'- `{p}`' for p in cov['input_sha256'])
    text += ['', '逐帧配对见 [frames.jsonl](frames.jsonl)，典型序列见 [propagation_cases.json](propagation_cases.json)，'
             '完整指标、输入 SHA256、逐场景及分桶覆盖见 [results.json](results.json)。', '']
    return '\n'.join(text)


def run(args, cfg):
    scene_tokens, records, meta, coverage = load_inputs(args.root, args.scene)
    by_scene = {}
    for scene, tokens in scene_tokens.items():
        by_scene[scene] = run_scene(scene, tokens, records, meta, cfg, args.key_mode)
        print(f'{scene} {TEST_SCENES[scene]}: scored {len(tokens)} native frames', flush=True)
    rows = [r for rs in by_scene.values() for r in rs]
    valid = [r['rho'] for r in rows if r['rho'] is not None]
    median = statistics.median(valid) if valid else None
    groups = {'all': rows, 'low': [], 'high': [], 'undefined': []}
    for r in rows:
        group = 'undefined' if r['rho'] is None else ('low' if r['rho'] <= median else 'high')
        r['stratum'] = group
        groups[group].append(r)
    cases = propagation_cases(by_scene)
    doc = {
        'key_mode': args.key_mode, 'coverage': coverage, 'config': asdict(cfg),
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
        'geometry_and_evaluation': {
            'current_cost': 'same-class Euclidean world XY centre distance from saved 3D detector outputs',
            'keys': ('预测键只用本侧当前和过去的已保存检测框及姿态。' if args.key_mode == 'pred' else
                     'Oracle 仅在同侧检测框成功链接该侧 GT 时提供局部键，不强制跨侧真值配对；不是实证上必优。'),
            'annotation_source': 'full same-sample intersection of side instance_token sets, cross-checked with gt_eval_only',
            'detector_eval_link': 'same-class oriented local BEV IoU >= threshold, maximize link count then total IoU',
            'adjacency': 'trailing lag, common annotated identities at both times on both sides; directed 2NN in 3D',
            'median_ties': 'low', 'undefined': 'separate stratum and included in all',
            'budget_activation_denominator': 'all frames in the reported row',
            'tie_policy': 'saved detector order, zero saving rejects, remaining ties by pinned SciPy',
        },
        'detections': {s: sum(len(r['targets'][s]) for r in rows) for s in SIDES},
        'gt_reachable_from_both_detectors': sum(len(r['correct_detected_edges']) for r in rows),
        'adjacency_median': median,
        'adjacency_undefined_reasons': dict(Counter(r['rho_undefined_reason'] for r in groups['undefined'])),
        'strata': {b: summarize(rs, cfg) for b, rs in groups.items()},
        'by_scene': {sc: summarize(rs, cfg) for sc, rs in by_scene.items()},
        'propagation_cases': {k: v for k, v in cases.items() if k != 'cases'},
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for name, value in [('results.json', doc), ('propagation_cases.json', cases)]:
        (args.out_dir / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    (args.out_dir / 'results.md').write_text(render(doc, cases), encoding='utf-8')
    with (args.out_dir / 'frames.jsonl').open('w', encoding='utf-8') as fp:
        for r in rows:
            fp.write(json.dumps(r, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({'key_mode': args.key_mode, 'frames': len(rows), 'results': str(args.out_dir / 'results.json'),
                      'arms': doc['strata']['all']['arms'], 'propagation_cases': doc['propagation_cases']}, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT, help='workspace root containing datasets and runs')
    p.add_argument('--out-dir', type=Path, required=True, help='new directory for results; never overwritten')
    p.add_argument('--scene', choices=[*TEST_SCENES, *TEST_SCENES.values()], help='limit to one named test scene for smoke testing')
    p.add_argument('--key_mode', choices=['pred', 'oracle'], default='pred')
    defaults = asdict(Config())
    for field_name, value in defaults.items():
        p.add_argument('--' + field_name, type=type(value), default=value)
    args = p.parse_args()
    cfg = Config(**{f: getattr(args, f) for f in defaults})
    if (any(not isfinite(v) or v < 0 for v in asdict(cfg).values())
            or min(cfg.tmax, cfg.tau, cfg.kappa, cfg.track_base_m, cfg.track_max_gap_s) <= 0
            or not 0 < cfg.eval_bev_iou <= 1 or cfg.adjacency_lag_frames < 1):
        p.error('invalid numeric configuration')
    if args.out_dir.exists():
        p.error(f'output directory already exists: {args.out_dir}')
    run(args, cfg)


if __name__ == '__main__':
    main()
