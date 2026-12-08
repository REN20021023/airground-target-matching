"""Freeze, publish and score one built-in synthetic R-E scene. No dataset inputs."""
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import pi, sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding

from .annotation_export_stream import GRIFFIN_EXPORT_LAYOUT
from .annotation_inventory import AnnotationLimits, CoverageClaim
from .common_reference import FramePair, ReferencePlan
from .evaluation_metadata import MetadataSources, PinnedMetadataTable
from .evaluation_projection import LEGACY_LIDAR_BOX7
from .freeze_current_graph import FRAME_COLUMNS, ROSTER_SCHEMA
from .paired_evaluation import PairCounts, PlannedFrame, PlanScore
from .publish_current_graph import (
    GEOMETRY_SCHEMA, FrameGeometry, PinnedGeometryFile, PublicationPlan, RelationParameters, publish_current_graph,
)
from .published_evaluation import SideEvaluationInputs, score_published_files


SIDES = ('ground', 'aerial')
GEOMETRY_INPUTS = ('memory', 'pinned-file')
PLAN, RELEASE, SCENE = 'synthetic-re-smoke-v1', 'synthetic-release', 'synthetic-scene'
FRAMES = ('toy-pred-1', 'toy-pred-2', 'toy-pred-3')
TIMES = (100_000, 200_000, 300_000)
PREDICTION_SCENE = 'toy-prediction-scene'
REJECT_G, REJECT_A = 2., 3.
Q = (1., 0., 0., 0.)
BOX_SIZE = (1., 2., 2.)
LABELS = ('car', 'car', 'pedestrian')
TRANSFORMS = {'ground': ((2, 1, 3), (10, -4, 1)), 'aerial': ((-2, 4, 1), (5, 6, 2))}
BOTTOM_CENTRES = {'ground': ((-13, 3, -5), (-11, 3, -5), (-11, 6, -5)),
                  'aerial': ((-3, -11, -4), (-3, -9, -4), (0, -11, -4))}

# Independent of the cache order and any selected matching. The first two
# frames have one jointly missed identity; the third has no predictions.
REFERENCE_LAYOUT = {
    'ground': (('left', 'car', (-1, 0, 0)), ('right', 'car', (1, 0, 0)),
               ('walker', 'pedestrian', (1, 3, 0)), ('missed', 'car', (20, 20, 0))),
    'aerial': (('left', 'car', (0, 1, 0)), ('right', 'car', (0, -1, 0)),
               ('walker', 'pedestrian', (3, -1, 0)), ('missed', 'car', (20, 20, 0))),
}


@dataclass(frozen=True, slots=True)
class _SceneFixture:
    plan_ref: str
    scene_ref: str
    prediction_scene: str
    frame_refs: tuple[str, ...]
    times: tuple[int, ...]
    predicted_frames: tuple[str, ...]
    reference_frames: dict[str, tuple]
    reference_counts: tuple[int, ...]
    geometry_frame: str | None = None
    reference_prefix: str = 'toy'

    @property
    def scope(self):
        return f'{RELEASE}/{self.scene_ref}/identities'


_SINGLE_SCENE = _SceneFixture(
    PLAN, SCENE, PREDICTION_SCENE, FRAMES, TIMES, FRAMES[:2],
    {side: (layout, layout, (('empty-frame-shared', 'car', (40, 40, 0)),))
     for side, layout in REFERENCE_LAYOUT.items()},
    (4, 4, 1), geometry_frame=FRAMES[0],
)
_TOY_PARAMETERS = RelationParameters(0., 2, 128, 2., 3, .1)


@dataclass(frozen=True, slots=True)
class _SceneRun:
    plan: PublicationPlan
    publication_sha256: str
    frozen: dict
    published: list[dict]
    score: PlanScore


def _json_line(data):
    return (json.dumps(data, allow_nan=False, separators=(',', ':')) + '\n').encode()


def _write(path, raw):
    with path.open('xb') as out:
        out.write(raw)
    return sha256(raw).hexdigest()


def _metadata_rows(side, scene, samples, times):
    cal, ego = TRANSFORMS[side]
    records = tuple(zip(samples, times, strict=True))
    return {
        'sample': [dict(token=s, timestamp=t, scene_token=scene) for s, t in records],
        'sample_data': [dict(token=f'top-{s}', sample_token=s, timestamp=t, is_key_frame=True,
                             calibrated_sensor_token='cal', ego_pose_token=f'pose-{s}') for s, t in records],
        'calibrated_sensor': [dict(token='cal', sensor_token='lidar', rotation=Q, translation=cal)],
        'sensor': [dict(token='lidar', channel='LIDAR_TOP', modality='LIDAR')],
        'ego_pose': [dict(token=f'pose-{s}', timestamp=t, rotation=Q, translation=ego) for s, t in records],
        'category': [dict(token=label, name=label) for label in ('car', 'pedestrian')],
    }


def _predictions_for(side, sample, fixture):
    if sample not in fixture.predicted_frames:
        return {'targets': []}
    return {'targets': [
        {'det_local_id': f'{side}:{sample}:{i}', 'class': label, 'score': .9,
         'box7': (*position, *BOX_SIZE, -pi / 2)}
        for i, (position, label) in enumerate(zip(BOTTOM_CENTRES[side], LABELS, strict=True))
    ]}


def _freeze(root, fixture):
    records = []
    for sample in fixture.frame_refs:
        row = dict(sample_token=sample, scene_token=fixture.prediction_scene, split='calib')
        row.update((side, _predictions_for(side, sample, fixture)) for side in SIDES)
        row['gt_eval_only'] = {'not_a_reference': True}
        records.append(_json_line(row))
    pins = {'boxes.jsonl': _write(root / 'boxes.jsonl', b''.join(records))}
    sides = {}
    for side in SIDES:
        directory = root / f'prediction-{side}'
        directory.mkdir()
        tables = _metadata_rows(side, fixture.prediction_scene, fixture.frame_refs, fixture.times)
        for table in ('sample_data', 'sensor', 'calibrated_sensor', 'ego_pose'):
            path = directory / f'{table}.json'
            pins[str(path.relative_to(root))] = _write(path, _json_line(tables[table]))
        sides[side] = dict(converted_directory=directory.name, calibration_and_pose_channel='LIDAR_TOP')
    roster = root / 'roster.json'
    roster_pin = _write(roster, _json_line(dict(
        schema=ROSTER_SCHEMA, release=RELEASE, selection={'kept_role': 'calib'}, frame_columns=FRAME_COLUMNS,
        sources=dict(saved_box_jsonl='boxes.jsonl', sides=sides, sha256=pins),
        scenes=[dict(native_scene=fixture.scene_ref, converted_scene_token=fixture.prediction_scene,
                     planned_frame_pairs=len(fixture.frame_refs), frames=[
                         (f'{i:06}', sample, t, i) for i, (sample, t) in
                         enumerate(zip(fixture.frame_refs, fixture.times, strict=True), start=1)])],
    )))
    path = root / 'snapshot.json'
    result = subprocess.run(
        [sys.executable, '-I', '-B', str(Path(__file__).with_name('freeze_current_graph.py')),
         '--root', str(root), '--roster', str(roster), '--roster-sha256', roster_pin, '--scene', fixture.scene_ref,
         '--reject-ground-m', str(REJECT_G), '--reject-aerial-m', str(REJECT_A), '--out', str(path)],
        capture_output=True, text=True, timeout=8,
    )
    if result.returncode != 0:
        raise RuntimeError(f'synthetic prediction freeze exited {result.returncode}: {result.stderr.strip()}')
    return path


def _side_reference(root, side, samples, fixture, *, annotation_layout):
    directory = root / f'reference-{side}'
    directory.mkdir()
    scene = f'{fixture.reference_prefix}-reference-scene-{side}'
    tables = {}
    for name, records in _metadata_rows(side, scene, samples, fixture.times).items():
        path = directory / f'{name}.json'
        tables[name] = PinnedMetadataTable(path, _write(path, _json_line(records)), 8192, 1024, 32)
    rows = [dict(sample_token=sample, token=f'{sample}-{unit}', instance_token=unit, category_token=label,
                 translation=point, size=BOX_SIZE, rotation=Q)
            for sample, filled in zip(samples, fixture.reference_frames[side], strict=True)
            for unit, label, point in filled]
    path = directory / 'sample_annotation.json'
    raw = ((json.dumps(rows, indent=4, allow_nan=False) + '\n').encode()
           if annotation_layout == GRIFFIN_EXPORT_LAYOUT else _json_line(rows))
    pin = _write(path, raw)
    scope = fixture.scope
    coverage = {sample: CoverageClaim(fixture.plan_ref, sample, side, pin, count, f'{scope}/{sample}/coverage')
                for sample, count in zip(samples, fixture.reference_counts, strict=True)}
    metadata = MetadataSources(fixture.plan_ref, scope, side, scene, pin, tables,
                               {'car': 'car', 'pedestrian': 'pedestrian'}, f'{scope}/categories/{side}')
    return SideEvaluationInputs(path, coverage, AnnotationLimits(8192, 1024, 32, 16, layout=annotation_layout),
                                metadata)


def _compare_published(root, publication, snapshot_path, plan, pin, frozen, fixture, *, annotation_layout):
    indices = range(1, len(fixture.frame_refs) + 1)
    samples = {side: tuple(f'{fixture.reference_prefix}-{side}-reference-{i}' for i in indices) for side in SIDES}
    ground, aerial = (_side_reference(root, side, samples[side], fixture, annotation_layout=annotation_layout)
                      for side in SIDES)
    reject = frozen['config']['reject_cost_m']
    scope = fixture.scope
    pairs = []
    for sample, row, g, a in zip(fixture.frame_refs, frozen['frames'], samples['ground'], samples['aerial'], strict=True):
        truth_ref = f'{scope}/{sample}/v1'
        projected = PlannedFrame(sample, tuple(item['id'] for item in row['ground']),
                                 tuple(item['id'] for item in row['aerial']),
                                 tuple(tuple(edge) for edge in row['legal_edges']),
                                 reject['ground'], reject['aerial'], truth_ref)
        pairs.append(FramePair(ReferenceBinding(fixture.plan_ref, sample, projected.graph_ref, truth_ref), g, a))
    ref = ReferencePlan(fixture.plan_ref, scope, ground.metadata.annotation_sha256, aerial.metadata.annotation_sha256,
                        .75, tuple(pairs))
    return score_published_files(snapshot_path=snapshot_path, publication_plan=plan,
                                 publication_path=publication, publication_sha256=pin, reference_plan=ref,
                                 ground=ground, aerial=aerial, prediction_encoding=LEGACY_LIDAR_BOX7)


def _fixture_geometry(root, plan, transport, geometry_frame):
    # Distances and eligibility are fixed before creating evaluation files.
    geometry = {}
    if geometry_frame is not None:
        geometry[geometry_frame] = FrameGeometry(
            plan.snapshot_sha256, geometry_frame, 'toy-rigid-distance-fixture-v1', True,
            {(0, 1): 2., (0, 2): sqrt(13), (1, 2): 3.},
            {(0, 1): 2., (0, 2): 3., (1, 2): sqrt(13)},
        )
    if transport == 'memory':
        return geometry
    document = dict(schema=GEOMETRY_SCHEMA, plan_ref=plan.plan_ref,
                    snapshot_sha256=plan.snapshot_sha256, frames=[dict(
                        frame_ref=frame.frame_ref, geometry_ref=frame.geometry_ref,
                        ground_distances_m=[[*pair, d] for pair, d in frame.ground_distances.items()],
                        aerial_distances_m=[[*pair, d] for pair, d in frame.aerial_distances.items()],
                    ) for frame in geometry.values()])
    path = root / 'geometry.json'
    pin = _write(path, _json_line(document))
    return PinnedGeometryFile(path, pin, frozenset(geometry))


def _run_fixture_files(root, fixture, *, annotation_layout, geometry_input, parameters):
    snapshot_path = _freeze(root, fixture)
    snapshot_raw = snapshot_path.read_bytes()
    frozen = json.loads(snapshot_raw)
    plan = PublicationPlan(fixture.plan_ref, sha256(snapshot_raw).hexdigest(), fixture.frame_refs)
    geometry = _fixture_geometry(root, plan, geometry_input, fixture.geometry_frame)
    publication = root / 'publication.json'
    pin = publish_current_graph(snapshot_path=snapshot_path, plan=plan,
                                parameters=parameters, geometry=geometry, out=publication)
    score = _compare_published(root, publication, snapshot_path, plan, pin, frozen, fixture,
                               annotation_layout=annotation_layout)
    return _SceneRun(plan, pin, frozen, json.loads(publication.read_bytes())['frames'], score)


def run_smoke(*, annotation_layout='array', geometry_input='memory'):
    """Run only generated inputs in an ephemeral workspace; return actual output summaries."""
    if geometry_input not in GEOMETRY_INPUTS:
        raise ValueError('geometry_input must be memory or pinned-file')
    with TemporaryDirectory(prefix='rjy-re-scene-smoke-') as directory:
        result = _run_fixture_files(Path(directory), _SINGLE_SCENE,
                                    annotation_layout=annotation_layout, geometry_input=geometry_input,
                                    parameters=_TOY_PARAMETERS)
        plan, pin = result.plan, result.publication_sha256
        frozen, published, score = result.frozen, result.published, result.score
        if (tuple(row['relation_status'] for row in published)
                != ('relation_selected', 'geometry_unqualified', 'single_candidate')
                or score.baseline_total != PairCounts(2, 4, 7) or score.relation_total != PairCounts(4, 2, 5)):
            raise RuntimeError('synthetic scene did not produce the expected relation decisions and full-reference totals')

        frames = []
        for observation, decision, scored in zip(frozen['frames'], published, score.frames, strict=True):
            detail = {k: decision[k] for k in ('frame_ref', 'search_status', 'candidate_count',
                                               'relation_status', 'support_size', 'gap', 'geometry_ref')}
            detail.update(gt_total=scored.gt_total, frozen=dict(
                endpoint_counts={side: len(observation[side]) for side in SIDES},
                legal_edges=observation['legal_edges'],
            ))
            for arm in ('baseline', 'relation'):
                slot = getattr(scored, arm)
                detail[arm] = dict(pairs=decision[arm], status=slot.status, counts=asdict(slot.counts))
            frames.append(detail)
        return dict(schema='re-synthetic-scene-smoke-v1', scope='synthetic_only', scene=SCENE,
                    plan_ref=score.plan_ref, snapshot_sha256=plan.snapshot_sha256, publication_sha256=pin,
                    frames=frames, summary=dict(
                        gt_total=sum(frame.gt_total for frame in score.frames),
                        baseline=dict(counts=asdict(score.baseline_total), micro_f1=score.baseline_total.f1),
                        relation=dict(counts=asdict(score.relation_total), micro_f1=score.relation_total.f1),
                        delta_counts=score.delta_counts, delta_micro_f1=score.delta_micro_f1,
                    ))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--annotation-layout', choices=('array', GRIFFIN_EXPORT_LAYOUT), default='array',
                        help='layout of both built-in annotation tables (default: %(default)s)')
    parser.add_argument('--geometry-input', choices=GEOMETRY_INPUTS, default='memory',
                        help='transport for built-in geometry, not a file path (default: %(default)s)')
    args = parser.parse_args(argv)
    report = run_smoke(annotation_layout=args.annotation_layout, geometry_input=args.geometry_input)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
