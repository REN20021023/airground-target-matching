"""Resolve pinned same-side Griffin metadata for post-publication evaluation.

No discovery or default dataset paths. The caller declares the independent
sample pairs, side, scene and source pins, and obtains nominal times from the
exact SHA-checked prediction snapshot. This checks bindings and bytes, not
independent origin, annotation coverage, physical synchronization or geometry.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import re
from types import MappingProxyType

from tools.thesis_analysis.griffin_visibility_json_stream import JSONRecordStream
from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding, Side

from .common_reference import FramePair, ReferencePlan
from .evaluation_projection import CLASSES, CategoryMap, LidarKeyframe, RigidTransform, _identifier, _vector
from .paired_evaluation import PlannedFrame


_POSE_TABLES = ('sample', 'sample_data', 'calibrated_sensor', 'sensor', 'ego_pose')
_TABLES = (*_POSE_TABLES, 'category')


@dataclass(frozen=True, slots=True)
class PinnedMetadataTable:
    path: Path
    sha256: str
    max_bytes: int
    max_record_bytes: int
    max_records: int


@dataclass(frozen=True, slots=True)
class MetadataSources:
    """Explicit table pins and exact category-name rules for a single side/scene."""
    plan_ref: str
    identity_scope_ref: str
    side: Side
    scene_token: str
    annotation_sha256: str
    tables: Mapping[str, PinnedMetadataTable]
    category_name_to_label: Mapping[str, str]
    category_policy_ref: str


@dataclass(frozen=True, slots=True)
class EvaluationMetadata:
    keyframes: Mapping[str, LidarKeyframe | None]  # Logical plan keys, in plan order.
    categories: CategoryMap
    table_sha256: Mapping[str, str]  # Also available for frames with missing poses.


def _digest(value):
    return type(value) is str and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _text(row, key):
    value = row.get(key)
    if not _identifier(value):
        raise ValueError(f'missing or invalid metadata field {key!r}')
    return value


def _timestamp(row, expected, table):
    actual = row.get('timestamp')
    if type(actual) is not int or actual != expected:
        raise ValueError(f'{table} timestamp does not match the frozen nominal time')


def _read_table(name, spec, keep=None):
    """Retain only requested rows; all records count and must have unique tokens."""
    rows, seen = {}, set()
    remaining = spec.max_bytes
    try:
        stream = JSONRecordStream(layout='array', max_bytes=spec.max_bytes,
                                  max_record_bytes=spec.max_record_bytes, max_records=spec.max_records)
        with spec.path.open('rb', buffering=0) as src:
            while chunk := src.read(min(65536, remaining + 1)):
                remaining -= len(chunk)
                for envelope in stream.feed(chunk):
                    row = envelope['record']
                    token = _text(row, 'token')
                    if token in seen:
                        raise ValueError(f'duplicate token {token!r}')
                    seen.add(token)
                    if keep is None or keep(token, row):
                        rows[token] = row
        stream.finish()
        if stream.receipt()['received_sha256'] != spec.sha256:
            raise ValueError('whole-table SHA-256 does not match the supplied pin')
    except ValueError as exc:
        raise ValueError(f'{name}: {exc}') from exc
    return rows


def _planned_samples(plan, frames, side, times):
    if (type(frames) is not tuple or not frames or type(plan.frames) is not tuple
            or len(frames) != len(plan.frames) or not isinstance(times, Mapping)):
        raise ValueError('expected ordered frozen frames and their nominal timestamps')
    times = dict(times)
    samples, frame_refs = {}, set()
    for pair, frame in zip(plan.frames, frames, strict=True):
        if (type(pair) is not FramePair or type(frame) is not PlannedFrame or frame.frame_ref in frame_refs
                or type(pair.binding) is not ReferenceBinding
                or pair.binding != ReferenceBinding(plan.plan_ref, frame.frame_ref, frame.graph_ref,
                                                   frame.truth_evidence_ref)):
            raise ValueError('reference plan does not match the ordered frozen scoring bindings')
        sample = getattr(pair, f'{side}_sample_ref')
        timestamp = times.get(frame.frame_ref)
        if not _identifier(sample) or sample in samples or type(timestamp) is not int or timestamp < 0:
            raise ValueError('expected distinct side samples and explicit nonnegative integer nominal times')
        samples[sample] = (pair.binding, timestamp)
        frame_refs.add(frame.frame_ref)
    if times.keys() != frame_refs:
        raise ValueError('nominal timestamps must cover exactly the planned logical frames')
    return samples


def _rigid_transform(row, table):
    rotation = _vector(row.get('rotation'), 4, f'{table} wxyz quaternion')
    if not any(rotation):
        raise ValueError(f'{table} has a zero quaternion')
    return RigidTransform(rotation, _vector(row.get('translation'), 3, f'{table} translation'))


def _locator(*values):
    return json.dumps(values, ensure_ascii=True, separators=(',', ':'))


def _category_map(rows, policy, evidence_ref):
    by_name = {}
    for token, row in rows.items():
        name = _text(row, 'name')
        if name in by_name:
            raise ValueError(f'duplicate source category name {name!r}')
        by_name[name] = token
    if not policy.keys() <= by_name.keys():
        raise ValueError('category policy names are missing from the source table')
    return CategoryMap(MappingProxyType({by_name[name]: label for name, label in policy.items()}), evidence_ref)


def load_evaluation_metadata(*, plan: ReferencePlan, frames: tuple[PlannedFrame, ...], side: Side,
                             nominal_timestamps_us: Mapping[str, int], sources: MetadataSources
                             ) -> EvaluationMetadata:
    """Return one side's evaluation metadata after whole-table pin checks.

    Joins use only explicit tokens. A planned sample with no LiDAR TOP keyframe
    is unknown, not a no-link claim. Dangling used keyframe joins, duplicate
    candidates or mismatched nominal times raise instead of using a fallback.
    Category names absent from the policy remain unmapped; pass this category
    map and the corresponding keyframes together to the same-side projector.
    The per-table byte/record limits are input bounds, not hard process limits.
    """
    if (type(plan) is not ReferencePlan or not _identifier(plan.plan_ref)
            or not _identifier(plan.identity_scope_ref) or side not in ('ground', 'aerial')):
        raise ValueError('expected one side of an independent scene reference plan')
    annotation_pin = getattr(plan, f'{side}_source_sha256')
    if (type(sources) is not MetadataSources or not _digest(annotation_pin)
            or (sources.plan_ref, sources.identity_scope_ref, sources.side, sources.annotation_sha256)
            != (plan.plan_ref, plan.identity_scope_ref, side, annotation_pin) or not _identifier(sources.scene_token)):
        raise ValueError('metadata sources do not match the declared evaluation scope, side and annotation pin')
    if not isinstance(sources.tables, Mapping) or sources.tables.keys() != set(_TABLES):
        raise ValueError('expected exactly the six named metadata table pins')
    tables = dict(sources.tables)
    if any(type(spec) is not PinnedMetadataTable or not isinstance(spec.path, Path) or not _digest(spec.sha256)
           for spec in tables.values()):
        raise ValueError('each metadata table needs an explicit path and SHA-256 pin')
    if not isinstance(sources.category_name_to_label, Mapping) or not _identifier(sources.category_policy_ref):
        raise ValueError('expected an explicit category policy and its source locator')
    policy = dict(sources.category_name_to_label)
    if any(not _identifier(name) or not _identifier(label) or label not in CLASSES for name, label in policy.items()):
        raise ValueError('category rules must map exact names into the saved prediction vocabulary')
    planned = _planned_samples(plan, frames, side, nominal_timestamps_us)

    def require(name, tokens):
        rows = _read_table(name, tables[name], lambda token, _: token in tokens)
        if rows.keys() != tokens:
            raise ValueError(f'{name} is missing a required token')
        return rows

    samples = require('sample', planned.keys())
    for sample, (_, timestamp) in planned.items():
        row = samples[sample]
        if row.get('scene_token') != sources.scene_token:
            raise ValueError('planned sample has the wrong source scene')
        _timestamp(row, timestamp, 'sample')

    def planned_keyframe(_, row):
        if _text(row, 'sample_token') not in planned:
            return False
        flag = row.get('is_key_frame')
        if type(flag) is not bool:
            raise ValueError('planned sample_data requires a boolean keyframe flag')
        return flag

    key_rows = _read_table('sample_data', tables['sample_data'], planned_keyframe)
    cal_rows = require('calibrated_sensor', {_text(row, 'calibrated_sensor_token') for row in key_rows.values()})
    sensor_tokens = {token: _text(row, 'sensor_token') for token, row in cal_rows.items()}
    sensors = require('sensor', set(sensor_tokens.values()))
    lidar_rows = {}
    for row in key_rows.values():
        sensor = sensors[sensor_tokens[row['calibrated_sensor_token']]]
        if _text(sensor, 'channel') != 'LIDAR_TOP':
            continue
        sample = row['sample_token']
        if sensor.get('modality') != 'LIDAR' or sample in lidar_rows:
            raise ValueError('invalid or duplicate LIDAR_TOP keyframe for a planned sample')
        _timestamp(row, planned[sample][1], 'sample_data')
        lidar_rows[sample] = row

    poses = require('ego_pose', {_text(row, 'ego_pose_token') for row in lidar_rows.values()})
    pins = {name: tables[name].sha256 for name in _TABLES}
    pose_pins = tuple((name, pins[name]) for name in _POSE_TABLES)
    subject = (plan.plan_ref, plan.identity_scope_ref, side, sources.scene_token, annotation_pin)
    categories = _category_map(_read_table('category', tables['category']), policy,
                               _locator('re-eval-category-source-v1', subject, pins['category'],
                                        sources.category_policy_ref, sorted(policy.items())))

    keyframes = {}
    for sample, (binding, timestamp) in planned.items():
        frame = binding.frame_ref
        if sample not in lidar_rows:
            keyframes[frame] = None
            continue
        data = lidar_rows[sample]
        cal_token, pose_token = data['calibrated_sensor_token'], data['ego_pose_token']
        pose = poses[pose_token]
        _timestamp(pose, timestamp, 'ego_pose')
        evidence_ref = _locator('re-eval-lidar-keyframe-source-v1', subject, frame, sample, timestamp, pose_pins,
                                data['token'], cal_token, sensor_tokens[cal_token], pose_token)
        keyframes[frame] = LidarKeyframe(binding, side, frame, sample, timestamp,
                                        _rigid_transform(cal_rows[cal_token], 'calibrated_sensor'),
                                        _rigid_transform(pose, 'ego_pose'), evidence_ref)
    return EvaluationMetadata(MappingProxyType(keyframes), categories, MappingProxyType(pins))
