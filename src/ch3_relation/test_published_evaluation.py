"""Post-publication integration using only hand-made snapshot and reference files."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
from math import dist, pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments_real.ch3_relation.annotation_export_stream import GRIFFIN_EXPORT_LAYOUT
from experiments_real.ch3_relation.annotation_inventory import AnnotationLimits, CoverageClaim
from experiments_real.ch3_relation.common_reference import FramePair, ReferencePlan
from experiments_real.ch3_relation.evaluation_metadata import MetadataSources, PinnedMetadataTable
from experiments_real.ch3_relation.evaluation_projection import LEGACY_LIDAR_BOX7
from experiments_real.ch3_relation.paired_evaluation import PairCounts, PlannedFrame
from experiments_real.ch3_relation.publish_current_graph import (
    FrameGeometry, PublicationPlan, RelationParameters, publish_current_graph,
)
from experiments_real.ch3_relation.published_evaluation import SideEvaluationInputs, score_published_files
from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding


PLAN, SCOPE = 'toy-readback-plan', 'toy-release/toy-scene/identities'
FIRST, EMPTY = 'frozen-sample-1', 'frozen-sample-2'
FRAMES, TIMES = (FIRST, EMPTY), (100_000, 200_000)
SIDES = ('ground', 'aerial')
LABELS = ('car', 'car', 'pedestrian')
CENTRES = {'ground': ((-1, 0, 0), (1, 0, 0), (1, 3, 0)), 'aerial': ((0, 1, 0), (0, -1, 0), (1, 3, 0))}
TRANSFORMS = {'ground': ((1, 2, 3), (9, 8, 7)), 'aerial': ((4, -5, 6), (3, 20, 1))}
# The same opaque token deliberately denotes different classes on the two sides.
TOKEN = {'ground': {'car': 'shared-token', 'pedestrian': 'g-walker'},
         'aerial': {'car': 'a-car', 'pedestrian': 'shared-token'}}
NAME = {'car': 'automobile', 'pedestrian': 'walker'}
Q = (1., 0., 0., 0.)
G_IDS, A_IDS = ('g0', 'g1', 'g2'), ('a0', 'a1', 'a2')
EDGES = ((0, 0, sqrt(2)), (0, 1, sqrt(2)), (1, 0, sqrt(2)), (1, 1, sqrt(2)), (2, 2, 0.))


class OneReadPath(type(Path())):
    """Allow one real open of the snapshot; a second open is unavailable."""
    opened = False

    def open(self, *args, **kwargs):
        if self.opened:
            raise AssertionError('scoring reopened the verified prediction snapshot')
        self.opened = True
        return super().open(*args, **kwargs)


class PublishedEvaluationTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.snapshot = self.root / 'frozen.json'
        self.output = self.root / 'published.json'
        self.samples = {side: (f'{side}-ann1', f'{side}-ann2') for side in SIDES}
        self.sides = {side: self.side_inputs(side) for side in SIDES}
        self.frames = (PlannedFrame(FIRST, G_IDS, A_IDS, EDGES, 1., 2., 'reference-1'),
                       PlannedFrame(EMPTY, (), (), (), 1., 2., 'reference-2'))
        pairs = tuple(FramePair(ReferenceBinding(PLAN, frame.frame_ref, frame.graph_ref, frame.truth_evidence_ref), g, a)
                      for frame, g, a in zip(self.frames, self.samples['ground'], self.samples['aerial'], strict=True))
        self.reference = ReferencePlan(PLAN, SCOPE, self.sides['ground'].metadata.annotation_sha256,
                                       self.sides['aerial'].metadata.annotation_sha256, .75, pairs)
        first, second = (dict(native_frame_id=f'{index+1:06}', sample_token=sample, nominal_timestamp_us=time,
                              ground=[], aerial=[], legal_edges=[])
                         for index, (sample, time) in enumerate(zip(FRAMES, TIMES, strict=True)))
        for side, ids in zip(SIDES, (G_IDS, A_IDS), strict=True):
            offsets = [sum(axis) for axis in zip(*TRANSFORMS[side], strict=True)]
            for endpoint, label, world in zip(ids, LABELS, CENTRES[side], strict=True):
                x, y, z = (v - shift for v, shift in zip(world, offsets, strict=True))
                first[side].append({'id': endpoint, 'class': label, 'box7_lidar': [x, y, z-1., 1., 2., 2., -pi/2],
                                    'world_center_m': world})
        first['legal_edges'] = EDGES
        self.document = dict(schema='re-shared-current-input-v1', release='toy-release', scene='toy-scene',
                             converted_scene_token='toy-shared-scene', roster_sha256='1'*64,
                             source_sha256={'toy-predictions': '2'*64},
                             config=dict(current_cost='world_xy_center_distance_m', legality='equal_saved_class',
                                         reject_cost_m=dict(ground=1., aerial=2.), relation_geometry_qualified=None),
                             edge_columns=['ground_index', 'aerial_index', 'cost_m'], frames=[first, second])
        snapshot_pin = self.write_file(self.snapshot, self.document)
        self.publication_plan = PublicationPlan(PLAN, snapshot_pin, FRAMES)
        self.parameters = RelationParameters(0., 2, 128, 8., 3, 0.)
        g, a = ({(i, j): dist(points[i], points[j]) for i, j in combinations(range(3), 2)}
                for points in (CENTRES['ground'], CENTRES['aerial']))
        self.geometry = {FIRST: FrameGeometry(snapshot_pin, FIRST, 'toy/separate-distance-evidence', True, g, a)}
        self.pin = self.publish()

    def write_file(self, path, data):
        raw = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    def pinned_table(self, filename, rows):
        path = self.root / filename
        return PinnedMetadataTable(path, self.write_file(path, rows), 8192, 1024, 32)

    def side_inputs(self, side):
        first, second = self.samples[side]
        # These identity assignments are fixed in the reference fixture; they do
        # not read the selected edges in either arm. One identity is missed in
        # each frame, including the frame with no predictions at all.
        known = [('left', 'car', (-1, 0, 0)), ('right', 'car', (1, 0, 0)), ('ped', 'pedestrian', (1, 3, 0))]
        if side == 'aerial':
            known = [('right', 'car', (0, 1, 0)), ('left', 'car', (0, -1, 0)), ('ped', 'pedestrian', (1, 3, 0))]
        rows = [(first, *item) for item in known + [('missed-1', 'car', (30, 30, 0))]]
        rows.append((second, 'missed-2', 'car', (40, 40, 0)))
        ann_path = self.root / f'{side}-annotation.json'
        pin = self.write_file(ann_path, [dict(sample_token=sample, token=f'{side}-{unit}', instance_token=unit,
                                             category_token=TOKEN[side][label], translation=world,
                                             size=(1., 2., 2.), rotation=Q) for sample, unit, label, world in rows])
        coverage = {sample: CoverageClaim(PLAN, sample, side, pin, count, f'toy/{side}/coverage/{sample}')
                    for sample, count in ((first, 4), (second, 1))}
        scene = f'{side}-scene'
        cal, ego = TRANSFORMS[side]
        records = tuple(zip((first, second), TIMES, strict=True))
        tables = {
            'sample': [dict(token=sample, timestamp=ts, scene_token=scene) for sample, ts in records],
            'sample_data': [dict(token=f'top-{sample}', sample_token=sample, timestamp=ts, is_key_frame=True,
                                 calibrated_sensor_token='cal', ego_pose_token=f'pose-{sample}') for sample, ts in records],
            'calibrated_sensor': [dict(token='cal', sensor_token='top', rotation=Q, translation=cal)],
            'sensor': [dict(token='top', channel='LIDAR_TOP', modality='LIDAR')],
            'ego_pose': [dict(token=f'pose-{sample}', timestamp=ts, rotation=Q, translation=ego) for sample, ts in records],
            'category': [dict(token=token, name=NAME[label]) for label, token in TOKEN[side].items()],
        }
        metadata = MetadataSources(PLAN, SCOPE, side, scene, pin,
                                   {name: self.pinned_table(f'{side}-{name}.json', data) for name, data in tables.items()},
                                   {'automobile': 'car', 'walker': 'pedestrian'}, f'toy/policy/{side}')
        return SideEvaluationInputs(ann_path, coverage, AnnotationLimits(8192, 1024, 32, 16, 61), metadata)

    def publish(self, **changes):
        defaults = dict(snapshot_path=self.snapshot, plan=self.publication_plan, out=self.output,
                        geometry=self.geometry, parameters=self.parameters)
        return publish_current_graph(**(defaults | changes))

    def score(self, **changes):
        defaults = dict(snapshot_path=self.snapshot, publication_plan=self.publication_plan,
                        publication_path=self.output, publication_sha256=self.pin, reference_plan=self.reference,
                        ground=self.sides['ground'], aerial=self.sides['aerial'], prediction_encoding=LEGACY_LIDAR_BOX7)
        return score_published_files(**(defaults | changes))

    def test_one_verified_read_scores_actual_different_arms_and_keeps_empty_frame_fn(self):
        read_once = OneReadPath(self.snapshot)
        saved_publication = self.output.read_bytes()
        report = self.score(snapshot_path=read_once)
        self.assertTrue(read_once.opened)
        self.assertEqual(self.output.read_bytes(), saved_publication)
        self.assertEqual(tuple(row.frame_ref for row in report.frames), FRAMES)
        self.assertEqual(tuple(row.gt_total for row in report.frames), (4, 1))
        self.assertEqual(report.frames[1].baseline.counts, PairCounts(0, 0, 1))
        self.assertEqual(report.frames[1].relation.counts, PairCounts(0, 0, 1))
        self.assertEqual(report.baseline_total, PairCounts(1, 2, 4))
        self.assertEqual(report.relation_total, PairCounts(3, 0, 2))
        self.assertEqual(report.delta_counts, (2, -2, -2))
        self.assertEqual(report.delta_micro_f1, .5)

    def test_explicit_griffin_exports_score_both_arms_with_full_truth(self):
        sources = {}
        for side in SIDES:
            compact = self.sides[side]
            rows = json.loads(compact.annotation_path.read_bytes())
            rows.append(rows[0] | dict(sample_token=f'{side}-off-plan', token=f'{side}-outside',
                                       instance_token='outside'))
            raw = json.dumps(rows, indent=4, allow_nan=False).encode()
            if side == 'aerial':
                raw = raw.replace(b'\n', b'\r\n')
            path = self.root / f'{side}-griffin-annotation.json'
            with path.open('xb') as output:
                output.write(raw)
            pin = sha256(raw).hexdigest()
            sources[side] = replace(
                compact, annotation_path=path,
                coverage={sample: replace(claim, source_sha256=pin) for sample, claim in compact.coverage.items()},
                annotation_limits=replace(compact.annotation_limits, layout=GRIFFIN_EXPORT_LAYOUT),
                metadata=replace(compact.metadata, annotation_sha256=pin),
            )
        reference = replace(self.reference, ground_source_sha256=sources['ground'].metadata.annotation_sha256,
                            aerial_source_sha256=sources['aerial'].metadata.annotation_sha256)
        report = self.score(reference_plan=reference, **sources)
        self.assertEqual(tuple(row.gt_total for row in report.frames), (4, 1))
        empty = report.frames[1]
        self.assertEqual((empty.baseline.counts, empty.relation.counts), (PairCounts(0, 0, 1), PairCounts(0, 0, 1)))
        self.assertEqual((report.baseline_total, report.relation_total), (PairCounts(1, 2, 4), PairCounts(3, 0, 2)))
        self.assertEqual(report.delta_counts, (2, -2, -2))

    def test_explicit_griffin_layout_rejects_each_pinned_compact_table(self):
        # The same compact files and coverage are valid with the default layout.
        # Dropping the layout at either side would score instead of rejecting.
        for side in SIDES:
            compact = self.sides[side]
            wrong_layout = replace(compact, annotation_limits=replace(compact.annotation_limits,
                                                                       layout=GRIFFIN_EXPORT_LAYOUT))
            with self.subTest(side=side), self.assertRaisesRegex(ValueError, 'Griffin indent=4 annotation array framing'):
                self.score(**{side: wrong_layout})

    def test_changed_box_cannot_reuse_publications_even_if_scoring_graph_is_unchanged(self):
        variant, path = deepcopy(self.document), self.root / 'different-box.json'
        variant['frames'][0]['ground'][0]['box7_lidar'][0] += 4.
        new_pin = self.write_file(path, variant)
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch: prediction snapshot'):
            self.score(snapshot_path=path)
        with self.assertRaisesRegex(ValueError, 'publication is not bound to the full planned prediction snapshot'):
            self.score(snapshot_path=path, publication_plan=replace(self.publication_plan, snapshot_sha256=new_pin))

    def test_metadata_time_is_checked_against_the_newly_published_snapshot(self):
        variant, snapshot = deepcopy(self.document), self.root / 'different-time.json'
        variant['frames'][0]['nominal_timestamp_us'] += 1
        plan = replace(self.publication_plan, snapshot_sha256=self.write_file(snapshot, variant))
        output = self.root / 'new-publication.json'
        pin = self.publish(snapshot_path=snapshot, plan=plan, geometry={}, out=output)
        with self.assertRaisesRegex(ValueError, 'sample timestamp does not match the frozen nominal time'):
            self.score(snapshot_path=snapshot, publication_plan=plan, publication_path=output, publication_sha256=pin)

    def test_missing_ground_pose_withholds_scores_without_removing_truth(self):
        ground = self.sides['ground']
        tables = dict(ground.metadata.tables)
        rows = json.loads(tables['sample_data'].path.read_bytes())
        tables['sample_data'] = self.pinned_table('missing-first-pose.json', rows[1:])
        report = self.score(ground=replace(ground, metadata=replace(ground.metadata, tables=tables)))
        first, second = report.frames
        self.assertEqual(first.gt_total, 4)
        self.assertEqual(first.unknown_endpoints, frozenset(('ground', key) for key in G_IDS))
        self.assertEqual(first.baseline.status, 'reference_unqualified')
        self.assertEqual(first.relation.status, 'reference_unqualified')
        self.assertEqual(second.relation.counts, PairCounts(0, 0, 1))
        self.assertIsNone(report.delta_counts)

    def test_no_coverage_for_published_empty_is_not_a_zero_denominator(self):
        aerial = self.sides['aerial']
        sample = self.samples['aerial'][0]
        report = self.score(aerial=replace(aerial, coverage={sample: aerial.coverage[sample]}))
        first, empty = report.frames
        self.assertEqual(first.relation.counts, PairCounts(3, 0, 1))
        self.assertIsNone(empty.gt_total)
        self.assertEqual(empty.baseline.status, 'reference_unqualified')
        self.assertEqual(empty.relation.status, 'reference_unqualified')
        self.assertIsNone(report.baseline_total)
        self.assertIsNone(report.delta_counts)

    def test_full_reference_does_not_fill_an_unpublished_slot(self):
        output = self.root / 'capped-publication.json'
        pin = self.publish(out=output, parameters=replace(self.parameters, max_candidates=1))
        report = self.score(publication_path=output, publication_sha256=pin)
        self.assertEqual(report.frames[0].baseline.status, 'not_published')
        self.assertEqual(report.frames[0].relation.status, 'not_published')
        self.assertEqual(report.frames[1].relation.counts, PairCounts(0, 0, 1))
        self.assertIsNone(report.delta_counts)

    def test_independent_plan_order_graph_and_side_cannot_be_rebound(self):
        first, empty = self.reference.frames
        bad_ref = replace(first, binding=replace(first.binding, graph_ref=empty.binding.graph_ref))
        for reference in (replace(self.reference, frames=(empty, first)), replace(self.reference, frames=(bad_ref, empty))):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                self.score(reference_plan=reference)
        with self.assertRaisesRegex(ValueError, 'side'):
            self.score(ground=self.sides['aerial'], aerial=self.sides['ground'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
