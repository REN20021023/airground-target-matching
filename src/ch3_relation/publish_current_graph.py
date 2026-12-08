"""Publish R-E's two slots from one pinned prediction-only snapshot.

The producer takes no evaluation reference. It uses the snapshot's original
legal edges and explicitly supplied, snapshot-bound geometry. This is a file
handoff, not a scene loader, geometry certifier, or authorization to run data.
"""
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from .freeze_current_graph import MAX_TABLE_BYTES, bounded_read, expect_digest, load_json
from .relation_gate import _distance_table, apply_relation_gate
from .search_near_optimal import search_near_optimal

if TYPE_CHECKING:
    from .paired_evaluation import PlannedFrame, PublishedMatching


PUBLICATION_SCHEMA = 're-current-publications-v1'
GEOMETRY_SCHEMA = 're-frame-geometry-v1'


@dataclass(frozen=True, slots=True)
class PublicationPlan:
    plan_ref: str
    snapshot_sha256: str
    frame_refs: tuple[str, ...]  # Independently planned ordered sample tokens.


@dataclass(frozen=True, slots=True)
class RelationParameters:
    epsilon_m: float
    max_candidates: int
    max_nodes: int
    scale_m: float
    q_min: int
    margin: float


@dataclass(frozen=True, slots=True)
class FrameGeometry:
    snapshot_sha256: str
    frame_ref: str
    geometry_ref: str
    qualified: bool | None
    ground_distances: Mapping[tuple[int, int], float | None]
    aerial_distances: Mapping[tuple[int, int], float | None]


@dataclass(frozen=True, slots=True)
class PinnedGeometryFile:
    """File pin and separately assessed eligible frames for those exact bytes.

    Neither the distance file nor the prediction snapshot grants eligibility.
    If no independent assessment is available, leave qualified_frames empty.
    """
    path: Path
    sha256: str
    qualified_frames: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _Frame:
    frame_ref: str
    ground: tuple[str, ...]
    aerial: tuple[str, ...]
    legal_edges: tuple[tuple[int, int, float], ...]


@dataclass(frozen=True, slots=True)
class ScoringReadback:
    """Scoring inputs and decoded snapshot rows, in the same plan order."""
    frames: tuple['PlannedFrame', ...]
    publications: tuple['PublishedMatching', ...]
    snapshot_rows: tuple[dict, ...]  # Treat these decoded rows as read-only.


def _token(value):
    return type(value) is str and bool(value.strip())


def _fields(value, fields, label):
    if type(value) is not dict or value.keys() != set(fields.split()):
        raise ValueError(f'invalid {label} fields')


def _read_pinned(path, pin, label):
    raw = bounded_read(path)
    expect_digest(sha256(raw).hexdigest(), pin, label)
    return load_json(raw)


def _endpoints(rows):
    if type(rows) is not list:
        raise ValueError('expected a frozen endpoint list')
    ids = []
    for row in rows:
        _fields(row, 'id class box7_lidar world_center_m', 'prediction endpoint')
        if not _token(row['id']):
            raise ValueError('invalid prediction endpoint ID')
        ids.append(row['id'])
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate prediction endpoint ID on one side')
    return tuple(ids)


def _load_snapshot(path, plan, *, retain_rows=False):
    if (not isinstance(plan, PublicationPlan) or not _token(plan.plan_ref)
            or type(plan.frame_refs) is not tuple or not plan.frame_refs
            or not all(map(_token, plan.frame_refs)) or len(set(plan.frame_refs)) != len(plan.frame_refs)):
        raise ValueError('expected a nonempty ordered plan of unique frames')
    data = _read_pinned(path, plan.snapshot_sha256, 'prediction snapshot')
    _fields(data, 'schema release scene converted_scene_token roster_sha256 source_sha256 config edge_columns frames',
            'prediction snapshot')
    config = data['config']
    _fields(config, 'current_cost legality reject_cost_m relation_geometry_qualified', 'snapshot configuration')
    reject = config['reject_cost_m']
    _fields(reject, 'ground aerial', 'rejection costs')
    rows = data['frames']
    if (data['schema'] != 're-shared-current-input-v1'
            or config['current_cost'] != 'world_xy_center_distance_m' or config['legality'] != 'equal_saved_class'
            or config['relation_geometry_qualified'] is not None
            or data['edge_columns'] != ['ground_index', 'aerial_index', 'cost_m']
            or type(rows) is not list or len(rows) != len(plan.frame_refs)):
        raise ValueError('unsupported prediction-only snapshot or wrong plan coverage')
    frames = []
    for expected, row in zip(plan.frame_refs, rows, strict=True):
        _fields(row, 'native_frame_id sample_token nominal_timestamp_us ground aerial legal_edges', 'prediction frame')
        if row['sample_token'] != expected:
            raise ValueError('snapshot frame order differs from the plan')
        edges = row['legal_edges']
        if type(edges) is not list or any(type(e) is not list or len(e) != 3 for e in edges):
            raise ValueError('invalid frozen edge columns')
        frames.append(_Frame(expected, _endpoints(row['ground']), _endpoints(row['aerial']),
                             tuple(tuple(edge) for edge in edges)))
    return tuple(frames), reject['ground'], reject['aerial'], tuple(rows) if retain_rows else ()


def _distance_rows(rows, size):
    """Wire rows are [lower endpoint index, higher index, metres or null]."""
    if type(rows) is not list:
        raise ValueError('expected geometry distance rows')
    table = {}
    for row in rows:
        if type(row) is not list or len(row) != 3 or any(type(i) is not int for i in row[:2]):
            raise ValueError('invalid geometry distance row')
        pair = row[0], row[1]
        if pair in table:
            raise ValueError('duplicate geometry distance pair')
        table[pair] = row[2]
    return _distance_table(table, size)


def _load_geometry_file(source, plan, frames):
    data = _read_pinned(source.path, source.sha256, 'relation geometry')
    _fields(data, 'schema plan_ref snapshot_sha256 frames', 'geometry document')
    if (data['schema'] != GEOMETRY_SCHEMA or data['plan_ref'] != plan.plan_ref
            or data['snapshot_sha256'] != plan.snapshot_sha256 or type(data['frames']) is not list):
        raise ValueError('geometry file does not match the publication plan and snapshot')
    by_frame = {frame.frame_ref: frame for frame in frames}
    if type(source.qualified_frames) is not frozenset or not source.qualified_frames <= by_frame.keys():
        raise ValueError('geometry qualification must name only planned frames')
    geometry = {}
    for row in data['frames']:
        _fields(row, 'frame_ref geometry_ref ground_distances_m aerial_distances_m', 'geometry frame')
        ref = row['frame_ref']
        if not _token(ref) or ref not in by_frame or ref in geometry or not _token(row['geometry_ref']):
            raise ValueError('invalid, duplicate or unplanned geometry frame')
        frame = by_frame[ref]
        geometry[ref] = FrameGeometry(
            plan.snapshot_sha256, ref, f"sha256:{source.sha256}/{row['geometry_ref']}",
            True if ref in source.qualified_frames else None,
            _distance_rows(row['ground_distances_m'], len(frame.ground)),
            _distance_rows(row['aerial_distances_m'], len(frame.aerial)),
        )
    return geometry


def _publish_frame(frame, reject_ground, reject_aerial, parameters, geometry):
    from .solve_current_graph import solve_baseline

    graph = dict(n_ground=len(frame.ground), n_aerial=len(frame.aerial), legal_edges=frame.legal_edges,
                 reject_ground_m=reject_ground, reject_aerial_m=reject_aerial)
    baseline = solve_baseline(**graph)
    graph_and_anchor = dict(graph, baseline_pairs=baseline.pairs, epsilon_m=parameters.epsilon_m)
    search = search_near_optimal(**graph_and_anchor, max_candidates=parameters.max_candidates,
                                 max_nodes=parameters.max_nodes)
    decision = apply_relation_gate(
        **graph_and_anchor, cover=search.cover,
        geometry_qualified=None if geometry is None else geometry.qualified,
        ground_distances={} if geometry is None else geometry.ground_distances,
        aerial_distances={} if geometry is None else geometry.aerial_distances,
        scale_m=parameters.scale_m, q_min=parameters.q_min, margin=parameters.margin,
    )
    # In this path the common cover replay is the only independent check of
    # the canonical anchor. A solver return alone does not qualify a fallback.
    return dict(frame_ref=frame.frame_ref, search_status=search.status, nodes_visited=search.nodes_visited,
                candidate_count=decision.candidate_count, relation_status=decision.status,
                geometry_ref=None if geometry is None else geometry.geometry_ref,
                support_size=None if decision.support is None else len(decision.support), gap=decision.gap,
                baseline=None if decision.selected is None else baseline.pairs, relation=decision.selected)


def publish_current_graph(*, snapshot_path: Path, plan: PublicationPlan, parameters: RelationParameters,
                          geometry: Mapping[str, FrameGeometry] | PinnedGeometryFile, out: Path) -> str:
    """Create a new publication file, then return the SHA-256 of its exact bytes.

    Each planned frame has two separate publication slots; null means no
    publication, while [] is an actually published empty matching. Absent
    independent geometry only withholds the comparison, not a verified fallback.
    A pinned geometry file is checked before solving any frame; malformed or
    misbound data is rejected, not treated as missing evidence.
    """
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'publication already exists: {out}')
    frames, reject_ground, reject_aerial, _ = _load_snapshot(snapshot_path, plan)
    if isinstance(geometry, PinnedGeometryFile):
        geometry = _load_geometry_file(geometry, plan, frames)
    if not isinstance(geometry, Mapping) or not geometry.keys() <= set(plan.frame_refs):
        raise ValueError('geometry must be supplied only for frames in the plan')
    for frame_ref, supplied in geometry.items():
        if (not isinstance(supplied, FrameGeometry) or supplied.snapshot_sha256 != plan.snapshot_sha256
                or supplied.frame_ref != frame_ref or not _token(supplied.geometry_ref)):
            raise ValueError('geometry is not bound to the prediction snapshot and frame')
    rows = [_publish_frame(frame, reject_ground, reject_aerial, parameters, geometry.get(frame.frame_ref))
            for frame in frames]
    document = dict(schema=PUBLICATION_SCHEMA, plan_ref=plan.plan_ref, snapshot_sha256=plan.snapshot_sha256,
                    parameters=asdict(parameters), frames=rows)
    raw = (json.dumps(document, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if len(raw) > MAX_TABLE_BYTES:
        raise ValueError('publication file would exceed the reader byte limit')
    with NamedTemporaryFile(dir=out.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.link(tmp.name, out)  # Atomic visibility and no overwrite, also on a race.
    return sha256(raw).hexdigest()


def load_scoring_readback(*, snapshot_path: Path, plan: PublicationPlan, publication_path: Path,
                          publication_sha256: str, truth_evidence_refs: Mapping[str, str]) -> ScoringReadback:
    """Verify both file pins; return observation rows from that same snapshot read.

    No truth claims are resolved. The snapshot rows are not reconstructed from
    the scoring graph, which omits their box and timestamp values.
    """
    from .paired_evaluation import PlannedFrame, PublishedMatching

    frames, reject_ground, reject_aerial, snapshot_rows = _load_snapshot(snapshot_path, plan, retain_rows=True)
    data = _read_pinned(publication_path, publication_sha256, 'publication')
    _fields(data, 'schema plan_ref snapshot_sha256 parameters frames', 'publication')
    rows = data['frames']
    if (data['schema'] != PUBLICATION_SCHEMA or data['plan_ref'] != plan.plan_ref
            or data['snapshot_sha256'] != plan.snapshot_sha256
            or type(rows) is not list or len(rows) != len(frames)):
        raise ValueError('publication is not bound to the full planned prediction snapshot')
    if not isinstance(truth_evidence_refs, Mapping) or truth_evidence_refs.keys() != set(plan.frame_refs):
        raise ValueError('expected an independent evaluation version for each planned frame')

    projected, publications = [], []
    for frame, row in zip(frames, rows, strict=True):
        _fields(row, 'frame_ref search_status nodes_visited candidate_count relation_status '
                    'geometry_ref support_size gap baseline relation', 'publication frame')
        if row['frame_ref'] != frame.frame_ref:
            raise ValueError('publication frame order differs from the plan')
        planned = PlannedFrame(frame.frame_ref, frame.ground, frame.aerial, frame.legal_edges,
                               reject_ground, reject_aerial, truth_evidence_refs[frame.frame_ref])
        projected.append(planned)
        count = row['candidate_count']
        if row['relation_status'] == 'candidate_unverified':
            if count is not None or row['baseline'] is not None or row['relation'] is not None:
                raise ValueError('unverified frame cannot contain an arm publication')
            continue
        if type(count) is not int or count < 1 or row['baseline'] is None or row['relation'] is None:
            raise ValueError('verified frame must contain both arm publications')
        for arm in ('baseline', 'relation'):
            pairs = row[arm]
            if type(pairs) is not list or any(type(pair) is not list or len(pair) != 2 for pair in pairs):
                raise ValueError('invalid published matching records')
            publications.append(PublishedMatching(plan.plan_ref, frame.frame_ref, planned.graph_ref, arm,
                                                  tuple(tuple(pair) for pair in pairs)))
    return ScoringReadback(tuple(projected), tuple(publications), snapshot_rows)


def load_scoring_inputs(*, snapshot_path: Path, plan: PublicationPlan, publication_path: Path,
                        publication_sha256: str, truth_evidence_refs: Mapping[str, str]):
    """Keep the graph-and-publication-only interface for existing scorers."""
    verified = load_scoring_readback(snapshot_path=snapshot_path, plan=plan, publication_path=publication_path,
                                     publication_sha256=publication_sha256, truth_evidence_refs=truth_evidence_refs)
    return verified.frames, verified.publications
