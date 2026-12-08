"""Convert the two kinds of boxes to one side's local LiDAR BEV, for evaluation.

The caller must supply the frame row from the exact SHA-checked prediction
snapshot, independently paired annotation inventory, and source-bound category
and pose declarations. These checks compare supplied bindings; they do not
identify the source convention or certify full snapshot bytes, poses, or timing.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import json
from math import atan2, fsum, hypot, isfinite, pi
import re
from sys import float_info

from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding, Side

from .annotation_inventory import AnnotationInventory, FrameInventory
from .common_reference import FramePair, SideProjection, _instance_ids
from .paired_evaluation import PlannedFrame
from .side_link import BevBox


LEGACY_LIDAR_BOX7 = 'griffin-mmdet3d-v0.17.1-lidar-wlh-cw'
CLASSES = frozenset(('car', 'bicycle', 'pedestrian'))
# The converter angle is undefined at (0, 0); allow for roundoff from the
# normalized rotation products. This is not an IoU or time tolerance.
_YAW_ROUNDOFF = 32 * float_info.epsilon


@dataclass(frozen=True, slots=True)
class RigidTransform:
    """Rotate wxyz, then translate in the parent frame in metres."""
    rotation_wxyz: tuple[float, float, float, float]
    translation_m: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class LidarKeyframe:
    """Declared same-side LIDAR_TOP keyframe of the paired source sample."""
    binding: ReferenceBinding
    side: Side
    sample_ref: str
    annotation_sample_ref: str
    timestamp_us: int
    lidar_to_ego: RigidTransform
    ego_to_world: RigidTransform
    evidence_ref: str


@dataclass(frozen=True, slots=True)
class CategoryMap:
    """Declared source category tokens mapped to the saved prediction vocabulary."""
    by_token: Mapping[str, str]
    evidence_ref: str


def _identifier(value):
    return type(value) is str and bool(value.strip())


def _vector(values, length, label):
    if (type(values) not in (list, tuple) or len(values) != length
            or any(type(v) not in (int, float) for v in values)):
        raise ValueError(f'invalid {label} vector')
    try:
        values = tuple(map(float, values))
    except OverflowError as exc:
        raise ValueError(f'{label} vector outside float64 range') from exc
    if not all(map(isfinite, values)):
        raise ValueError(f'nonfinite {label} vector')
    return values


def _rotation(values):
    q = _vector(values, 4, 'wxyz quaternion')
    scale = max(map(abs, q))
    if scale == 0.:
        raise ValueError('zero wxyz quaternion')
    q = tuple(v / scale for v in q)
    norm = hypot(*q)
    w, x, y, z = (v / norm for v in q)
    return ((1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
            (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
            (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)))


def _inverse(transform):
    if type(transform) is not RigidTransform:
        raise ValueError('expected a rigid keyframe transform')
    return (tuple(zip(*_rotation(transform.rotation_wxyz), strict=True)),
            _vector(transform.translation_m, 3, 'pose translation'))


def _dot(a, b):
    return fsum(x*y for x, y in zip(a, b, strict=True))


def _into_local(point, inverse):
    rotation_t, translation = inverse
    delta = tuple(x - t for x, t in zip(point, translation, strict=True))
    if not all(map(isfinite, delta)):
        raise ValueError('unrepresentable pre-rotation centre offset')
    try:
        local = tuple(_dot(row, delta) for row in rotation_t)
    except OverflowError as exc:
        raise ValueError('unrepresentable transformed centre') from exc
    if not all(map(isfinite, local)):
        raise ValueError('unrepresentable transformed centre')
    return local


def _predictions(snapshot, frame, side):
    for name in ('ground', 'aerial'):
        rows = snapshot.get(name)
        if (type(rows) is not list or any(not isinstance(row, Mapping) for row in rows)
                or tuple(row.get('id') for row in rows) != getattr(frame, name)):
            raise ValueError('snapshot endpoints differ from frozen endpoint order')
    edges = snapshot.get('legal_edges')
    if type(edges) is not list or any(type(edge) is not list for edge in edges):
        raise ValueError('expected frozen edge columns')
    candidate = PlannedFrame(frame.frame_ref, frame.ground, frame.aerial, tuple(map(tuple, edges)),
                             frame.reject_ground_m, frame.reject_aerial_m, frame.truth_evidence_ref)
    if candidate.graph_ref != frame.graph_ref:
        raise ValueError('snapshot edges differ from the frozen scoring graph')
    result = {}
    for row in snapshot[side]:
        label = row.get('class')
        if not _identifier(label) or label not in CLASSES:
            raise ValueError(f'unmapped prediction class at {row["id"]!r}')
        x, y, _, w, l, h, yaw_cw = _vector(row.get('box7_lidar'), 7, 'legacy prediction box')
        if min(w, l, h) <= 0.:
            raise ValueError('prediction box dimensions must be positive')
        result[row['id']] = BevBox(label, x, y, w, l, -yaw_cw)
    return result


def _annotation_boxes(rows, category_map, cal_inv, ego_inv):
    # First row of R_cal.T @ R_ego.T. Only this row is needed for converter yaw.
    lidar_x = tuple(_dot(cal_inv[0][0], col) for col in zip(*ego_inv[0], strict=True))
    result = {}
    for row in rows:
        token = row.category_token
        if not _identifier(token) or token not in category_map:
            raise ValueError(f'unmapped annotation category at {row.token!r}')
        xyz = _vector(row.translation, 3, 'annotation centre')
        x, y, _ = _into_local(_into_local(xyz, ego_inv), cal_inv)
        w, l, h = _vector(row.size, 3, 'annotation size')
        if min(w, l, h) <= 0.:
            raise ValueError('annotation box dimensions must be positive')
        forward, left, _ = zip(*_rotation(row.rotation), strict=True)
        # Legacy pyquaternion yaw_pitch_roll[0] uses (-R[0,1], R[0,0]),
        # not the azimuth of the projected forwards vector (R[1,0], R[0,0]).
        u, v = _dot(lidar_x, forward), -_dot(lidar_x, left)
        if hypot(u, v) <= _YAW_ROUNDOFF:
            raise ValueError(f'undefined legacy annotation yaw at {row.token!r}')
        result[row.token] = BevBox(category_map[token], x, y, w, l, atan2(v, u) + pi/2)
    return result


def project_evaluation_side(*, pair: FramePair, frame: PlannedFrame, side: Side,
                            snapshot_frame: Mapping, inventory: AnnotationInventory,
                            pose: LidarKeyframe | None, categories: CategoryMap,
                            prediction_encoding: str) -> SideProjection | None:
    """Return a complete same-side projection, or preserve missing evidence.

    A missing pose with nonempty covered annotations withholds the projection;
    callers must omit it from assembly. Covered empty and unqualified inventory
    instead carry {} and None annotation boxes, respectively. Wrong bindings,
    invalid dimensions, and unmapped classes raise rather than dropping rows.
    The output is the legacy yaw-only rectangle, not a tilted 3D silhouette.
    """
    if type(pair) is not FramePair or type(frame) is not PlannedFrame or side not in ('ground', 'aerial'):
        raise ValueError('expected an independently paired evaluation frame and side')
    binding = pair.binding
    if (type(binding) is not ReferenceBinding or not _identifier(binding.protocol_ref)
            or binding != ReferenceBinding(binding.protocol_ref, frame.frame_ref, frame.graph_ref,
                                            frame.truth_evidence_ref)):
        raise ValueError('evaluation pair differs from the frozen scoring binding')
    if (not isinstance(snapshot_frame, Mapping) or snapshot_frame.get('sample_token') != frame.frame_ref
            or not _identifier(snapshot_frame.get('native_frame_id'))
            or type(snapshot_frame.get('nominal_timestamp_us')) is not int
            or snapshot_frame['nominal_timestamp_us'] < 0 or prediction_encoding != LEGACY_LIDAR_BOX7):
        raise ValueError('wrong frozen sample, nominal timestamp or legacy prediction encoding')
    sample_ref = getattr(pair, f'{side}_sample_ref')
    if (not _identifier(sample_ref) or type(inventory) is not AnnotationInventory
            or (inventory.plan_ref, inventory.side) != (binding.protocol_ref, side)
            or type(inventory.source_sha256) is not str or re.fullmatch(r'[0-9a-f]{64}', inventory.source_sha256) is None
            or type(inventory.frames) is not tuple or any(type(item) is not FrameInventory for item in inventory.frames)):
        raise ValueError('annotation inventory has the wrong plan, side or source digest')
    matching = [item for item in inventory.frames if item.frame_ref == sample_ref]
    if len(matching) != 1:
        raise ValueError('expected exactly one inventory for the planned side sample')
    stored = matching[0]
    _instance_ids(stored)  # Use the same coverage and uniqueness checks as assembly.
    if (type(categories) is not CategoryMap or not _identifier(categories.evidence_ref)
            or not isinstance(categories.by_token, Mapping)
            or any(not _identifier(token) or not _identifier(label) or label not in CLASSES
                   for token, label in categories.by_token.items())):
        raise ValueError('expected an explicit category mapping and source locator')

    timestamp = snapshot_frame['nominal_timestamp_us']
    if pose is not None:
        if (type(pose) is not LidarKeyframe or type(pose.timestamp_us) is not int
                or (pose.binding, pose.side, pose.sample_ref, pose.annotation_sample_ref, pose.timestamp_us)
                != (binding, side, frame.frame_ref, sample_ref, timestamp) or not _identifier(pose.evidence_ref)):
            raise ValueError('wrong LiDAR keyframe binding, side, sample, timestamp or source locator')
        cal_inv, ego_inv = _inverse(pose.lidar_to_ego), _inverse(pose.ego_to_world)

    predictions = _predictions(snapshot_frame, frame, side)
    rows = stored.annotations
    annotations = None if rows is None else {}
    if rows:
        if pose is None:
            return None
        annotations = _annotation_boxes(rows, categories.by_token, cal_inv, ego_inv)

    locator = json.dumps(('re-eval-local-lidar-v1', prediction_encoding, snapshot_frame['native_frame_id'], timestamp,
                          categories.evidence_ref, None if pose is None else pose.evidence_ref), separators=(',', ':'))
    return SideProjection(binding, side, sample_ref, inventory.source_sha256, locator, predictions, annotations)
