#!/usr/bin/env python3
"""Prepare one scene's prediction-only R-E input. No allocation or evaluation.

The frozen frame order comes from the pinned roster. Both arms are to consume
this same output file. The preparer hashes the mixed cache bytes, decodes only
the selected rows' prediction prefixes, and does not open annotation tables.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum, hypot, isfinite
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


ROSTER_SCHEMA = 'griffin25m-re-development-roster-v1'
FRAME_COLUMNS = ['native_frame_id', 'shared_converted_sample_token',
                 'converted_nominal_timestamp_us', 'saved_box_jsonl_line_1based']
SIDES = ('ground', 'aerial')
LIDAR = 'LIDAR_TOP'
EVAL_SUFFIX = re.compile(rb',[ \t\r]*"gt_eval_only"[ \t\r]*:')
# Refuse unsupported source sizes instead of reading or emitting a prefix.
MAX_TABLE_BYTES = 32 << 20
MAX_CACHE_LINE_BYTES = 2 << 20


@dataclass(frozen=True, slots=True)
class Slot:
    frame: str
    sample: str
    timestamp: int
    cache_line: int


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def load_json(raw):
    return json.loads(raw, object_pairs_hook=unique_keys)


def expect_digest(got, want, label):
    if not isinstance(want, str) or not re.fullmatch('[0-9a-f]{64}', want) or got != want:
        raise ValueError(f'SHA-256 mismatch: {label}')


def bounded_read(path):
    with path.open('rb') as fp:
        raw = fp.read(MAX_TABLE_BYTES + 1)
    if len(raw) > MAX_TABLE_BYTES:
        raise ValueError(f'input table exceeds byte limit: {path.name}')
    return raw


def select_scene(roster, name):
    if (roster['schema'] != ROSTER_SCHEMA or roster['frame_columns'] != FRAME_COLUMNS
            or roster['selection']['kept_role'] != 'calib'):
        raise ValueError('unsupported roster schema, frame columns or role')
    scenes = [s for s in roster['scenes'] if s['native_scene'] == name]
    if len(scenes) != 1:
        raise ValueError(f'scene is not unique in the roster: {name}')
    scene = scenes[0]
    slots = [Slot(*r) for r in scene['frames']]
    if not slots or len(slots) != scene['planned_frame_pairs']:
        raise ValueError('roster count does not match planned scene')
    for slot in slots:
        if (not isinstance(slot.frame, str) or not re.fullmatch('[0-9]{6}', slot.frame)
                or not isinstance(slot.sample, str) or not slot.sample
                or type(slot.timestamp) is not int or type(slot.cache_line) is not int
                or slot.cache_line < 1):
            raise ValueError('invalid planned frame key')
    if (any(len({getattr(slot, key) for slot in slots}) != len(slots)
            for key in ('frame', 'sample', 'cache_line'))
            or any(a.timestamp >= b.timestamp for a, b in zip(slots, slots[1:]))):
        raise ValueError('duplicate or out-of-order planned frame key')
    return scene['converted_scene_token'], slots


class PinnedSources:
    def __init__(self, root, pins):
        self.root = root.resolve()
        self.pins = pins
        self.checked = {}

    def path(self, name):
        relative = Path(name)
        full = (self.root / relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or not full.is_relative_to(self.root):
            raise ValueError(f'input path outside source root: {name}')
        if name not in self.pins:
            raise ValueError(f'input is not pinned in the roster: {name}')
        return full

    def verify(self, name, digest):
        expect_digest(digest, self.pins[name], name)
        self.checked[name] = digest

    def table(self, name):
        raw = bounded_read(self.path(name))
        self.verify(name, sha256(raw).hexdigest())
        return load_json(raw)

    def predictions(self, name, slots, scene):
        planned = {slot.cache_line: slot for slot in slots}
        records = {}
        digest = sha256()
        with self.path(name).open('rb') as fp:
            lines = iter(lambda: fp.readline(MAX_CACHE_LINE_BYTES + 1), b'')
            for i, line in enumerate(lines, 1):
                if len(line) > MAX_CACHE_LINE_BYTES:
                    raise ValueError(f'cache line exceeds byte limit: {i}')
                digest.update(line)
                if i not in planned:
                    continue
                # The pinned exporter puts this last. Do not decode the suffix
                # or copy any of its keys into the prediction snapshot.
                suffix = EVAL_SUFFIX.search(line)
                if suffix is None:
                    raise ValueError(f'unsupported mixed cache row format: {i}')
                records[i] = line[:suffix.start()] + b'}'
        self.verify(name, digest.hexdigest())
        missing = planned.keys() - records.keys()
        if missing:
            raise ValueError('missing planned cache rows: ' + ', '.join(planned[n].frame for n in sorted(missing)))
        result = {}
        for i, slot in planned.items():
            row = load_json(records[i])
            if (set(row) != {'sample_token', 'scene_token', 'split', *SIDES}
                    or (row['sample_token'], row['scene_token'], row['split']) != (slot.sample, scene, 'calib')):
                raise ValueError(f'cache row key mismatch: {slot.frame} at row {i}')
            result[slot.sample] = {s: row[s] for s in SIDES}
        return result


def indexed(rows):
    table = {row['token']: row for row in rows}
    if len(table) != len(rows):
        raise ValueError('duplicate token in coordinate metadata')
    return table


def vector(data, size, label):
    if not isinstance(data, list) or len(data) != size or any(type(x) not in (int, float) for x in data):
        raise ValueError(f'invalid {label} vector')
    values = tuple(float(x) for x in data)
    if not all(map(isfinite, values)):
        raise ValueError(f'nonfinite {label} vector')
    return values


def rigid(row):
    q = vector(row['rotation'], 4, 'quaternion')
    norm = hypot(*q)
    if not isfinite(norm) or norm == 0:
        raise ValueError('invalid quaternion norm')
    w, x, y, z = (v / norm for v in q)
    # Source quaternions are w,x,y,z. Rotate, then translate into parent frame.
    rotation = ((1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
                (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
                (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)))
    return rotation, vector(row['translation'], 3, 'translation')


def apply(transform, point):
    rotation, translation = transform
    return tuple(fsum(x*y for x, y in zip(row, point)) + t for row, t in zip(rotation, translation))


def load_transforms(sources, side, spec, slots):
    if spec['calibration_and_pose_channel'] != LIDAR:
        raise ValueError(f'unsupported source channel: {side}')
    directory = Path(spec['converted_directory'])

    def table(name):
        return sources.table(str(directory / f'{name}.json'))

    sensors = indexed(table('sensor'))
    calibrations = indexed(table('calibrated_sensor'))
    poses = indexed(table('ego_pose'))
    times = {slot.sample: slot.timestamp for slot in slots}
    transforms = {}
    for row in table('sample_data'):
        sample = row['sample_token']
        if sample not in times or row['is_key_frame'] is not True:
            continue
        cal = calibrations[row['calibrated_sensor_token']]
        if sensors[cal['sensor_token']]['channel'] != LIDAR:
            continue
        if sample in transforms:
            raise ValueError(f'duplicate LiDAR key frame: {side}/{sample}')
        pose = poses[row['ego_pose_token']]
        if row['timestamp'] != times[sample] or pose['timestamp'] != times[sample]:
            raise ValueError(f'LiDAR timestamp mismatch: {side}/{sample}')
        transforms[sample] = (rigid(cal), rigid(pose))
    if times.keys() - transforms.keys():
        raise ValueError(f'missing planned LiDAR key frame: {side}')
    return transforms


def endpoints(side, sample, observation, transforms):
    if set(observation) != {'targets'} or not isinstance(observation['targets'], list):
        raise ValueError(f'invalid prediction side: {side}/{sample}')
    cal, ego = transforms
    result = []
    for index, target in enumerate(observation['targets']):
        key = f'{side}:{sample}:{index}'
        if target['det_local_id'] != key:
            raise ValueError(f'endpoint order mismatch: {side}/{sample} index {index}')
        label = target['class']
        if not isinstance(label, str) or not label:
            raise ValueError(f'invalid predicted class: {key}')
        box = vector(target['box7'], 7, 'box')
        if min(box[3:6]) <= 0:
            raise ValueError(f'nonpositive box dimensions: {key}')
        x, y, bottom = box[:3]
        xyz = apply(ego, apply(cal, (x, y, bottom + box[5]/2)))
        if not all(map(isfinite, xyz)):
            raise ValueError(f'nonfinite world centre: {key}')
        result.append({'id': key, 'class': label, 'box7_lidar': box, 'world_center_m': xyz})
    return result


def legal_edges(ground, aerial):
    edges = []
    for i, g in enumerate(ground):
        gx, gy, _ = g['world_center_m']
        for j, a in enumerate(aerial):
            if g['class'] == a['class']:
                ax, ay, _ = a['world_center_m']
                cost = hypot(gx - ax, gy - ay)
                if not isfinite(cost):
                    raise ValueError(f'nonfinite current edge cost: {i},{j}')
                # Joint reject costs specify benefits, not graph legality.
                # Near-optimal candidates can use nonpositive-benefit edges.
                edges.append([i, j, cost])
    return edges


def snapshot(args):
    if (not all(isfinite(r) and r >= 0 for r in (args.reject_ground_m, args.reject_aerial_m))
            or not isfinite(args.reject_ground_m + args.reject_aerial_m)):
        raise ValueError('reject costs must be finite and nonnegative, with finite sum')
    raw = bounded_read(args.roster)
    fingerprint = sha256(raw).hexdigest()
    expect_digest(fingerprint, args.roster_sha256, 'roster')
    roster = load_json(raw)
    scene, slots = select_scene(roster, args.scene)
    spec = roster['sources']
    sources = PinnedSources(args.root, spec['sha256'])
    records = sources.predictions(spec['saved_box_jsonl'], slots, scene)
    transforms = {side: load_transforms(sources, side, spec['sides'][side], slots) for side in SIDES}
    frames = []
    for slot in slots:
        boxes = {side: endpoints(side, slot.sample, records[slot.sample][side], transforms[side][slot.sample])
                 for side in SIDES}
        frames.append({'native_frame_id': slot.frame, 'sample_token': slot.sample,
                       'nominal_timestamp_us': slot.timestamp, **boxes,
                       'legal_edges': legal_edges(boxes['ground'], boxes['aerial'])})
    return {'schema': 're-shared-current-input-v1', 'release': roster['release'], 'scene': args.scene,
            'converted_scene_token': scene, 'roster_sha256': fingerprint, 'source_sha256': sources.checked,
            'config': {'current_cost': 'world_xy_center_distance_m', 'legality': 'equal_saved_class',
                       'reject_cost_m': {'ground': args.reject_ground_m, 'aerial': args.reject_aerial_m},
                       'relation_geometry_qualified': None},
            'edge_columns': ['ground_index', 'aerial_index', 'cost_m'], 'frames': frames}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='root for pinned source paths')
    parser.add_argument('--roster', type=Path, required=True)
    parser.add_argument('--roster-sha256', required=True)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--reject-ground-m', type=float, required=True)
    parser.add_argument('--reject-aerial-m', type=float, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new output file in an existing directory')
    args = parser.parse_args()
    try:
        if args.out.exists() or args.out.is_symlink():
            raise ValueError('output already exists')
        payload = snapshot(args)
        raw = (json.dumps(payload, allow_nan=False, separators=(',', ':')) + '\n').encode()
        with NamedTemporaryFile(dir=args.out.parent) as fp:
            fp.write(raw)
            fp.flush()
            try:
                os.link(fp.name, args.out)
            except FileExistsError as exc:
                raise ValueError('output already exists') from exc
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.exit(2, f'could not freeze current graph: {exc}\n')
    print(f'{len(payload["frames"])} planned frame pairs; SHA-256 {sha256(raw).hexdigest()}')


if __name__ == '__main__':
    main()
