"""Synthetic metadata joins only; no stored dataset, inference, or real scoring."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments_real.ch3_relation.annotation_inventory import (
    AnnotationLimits, CoverageClaim, read_annotation_inventory,
)
from experiments_real.ch3_relation.common_reference import FramePair, ReferencePlan, assemble_common_references
from experiments_real.ch3_relation.evaluation_metadata import (
    MetadataSources, PinnedMetadataTable, load_evaluation_metadata,
)
from experiments_real.ch3_relation.evaluation_projection import LEGACY_LIDAR_BOX7, project_evaluation_side
from experiments_real.ch3_relation.paired_evaluation import PlannedFrame
from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding


PLAN, SCOPE, VERSION = 'toy-evaluation-plan', 'toy-release/one-identity-scope', 'toy-evidence-v1'
LOGICAL = ('frozen-first', 'frozen-second')
TIMES = (100_000, 220_000)
SIDES = ('ground', 'aerial')
SAMPLES = {'ground': ('gs:17', 'gs:27'), 'aerial': ('as:86', 'as:96')}
CALIBRATION = {'ground': (1., 2., 3.), 'aerial': (10., -2., -3.)}
EGO = {'ground': (9., 8., 7.), 'aerial': (-6., 13., 14.)}
LOCAL = {'ground': (2., 3., 3.), 'aerial': (8., 2., 2.)}  # Detector bottom centre.
QUATERNION = (1., 0., 0., 0.)
G_ID, A_ID = 'ground-prediction', 'aerial-prediction'


def scene(side):
    return f'{side}-separate-scene-token'


def category(side):
    return 'g-42c' if side == 'ground' else 'a-947'


def side_rows(side):
    first, second = SAMPLES[side]
    return {
        'sample': [dict(token=second, timestamp=TIMES[1], scene_token=scene(side)),
                   dict(token='other-scene-sample', timestamp=TIMES[0], scene_token='other-scene'),
                   dict(token=first, timestamp=TIMES[0], scene_token=scene(side), ego_pose_token='not-the-lidar-pose')],
        'sensor': [dict(token='camera', channel='CAM_FRONT', modality='CAM'),
                   dict(token='top', channel='LIDAR_TOP', modality='LIDAR')],
        'calibrated_sensor': [dict(token='cal-cam', sensor_token='camera'),
                              dict(token='cal-top', sensor_token='top', rotation=QUATERNION,
                                   translation=CALIBRATION[side], sensor2lidar_translation=(99., 99., 99.))],
        'ego_pose': [dict(token='pose-2', timestamp=TIMES[1], rotation=QUATERNION, translation=(50., 5., 0.)),
                     dict(token='pose-1', timestamp=TIMES[0], rotation=QUATERNION, translation=EGO[side])],
        'sample_data': [
            dict(token='cam-1', sample_token=first, ego_pose_token='another-camera-pose', calibrated_sensor_token='cal-cam',
                 timestamp=TIMES[0]+1, is_key_frame=True),
            dict(token='sweep-1', sample_token=first, ego_pose_token='sweep-pose', calibrated_sensor_token='cal-top',
                 timestamp=TIMES[0]-1, is_key_frame=False),
            dict(token='top-2', sample_token=second, ego_pose_token='pose-2', calibrated_sensor_token='cal-top',
                 timestamp=TIMES[1], is_key_frame=True),
            dict(token='top-1', sample_token=first, ego_pose_token='pose-1', calibrated_sensor_token='cal-top',
                 timestamp=TIMES[0], is_key_frame=True, filename=''),
            dict(token='top-unplanned', sample_token='other-scene-sample', ego_pose_token='pose-1',
                 calibrated_sensor_token='cal-top', timestamp=TIMES[0], is_key_frame=True),
        ],
        'category': [dict(token=category(side), name='automobile'), dict(token=f'{side}-walker', name='walker'),
                     dict(token=f'{side}-truck', name='truck')],
    }


class EvaluationMetadataTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.file_count = 0
        self.frames = (PlannedFrame(LOGICAL[0], (G_ID,), (A_ID,), ((0, 0, 0.),), 1., 1., VERSION),
                       PlannedFrame(LOGICAL[1], (), (), (), 1., 1., VERSION))
        self.pairs = tuple(FramePair(ReferenceBinding(PLAN, frame.frame_ref, frame.graph_ref, VERSION), g, a)
                           for frame, g, a in zip(self.frames, SAMPLES['ground'], SAMPLES['aerial'], strict=True))
        self.inventories = {side: self.inventory(side) for side in SIDES}
        self.plan = ReferencePlan(PLAN, SCOPE, self.inventories['ground'].source_sha256,
                                  self.inventories['aerial'].source_sha256, .75, self.pairs)
        self.times = dict(zip(reversed(LOGICAL), reversed(TIMES), strict=True))
        self.rows = {side: side_rows(side) for side in SIDES}
        self.sources = {side: MetadataSources(
            plan_ref=PLAN, identity_scope_ref=SCOPE, side=side, scene_token=scene(side),
            annotation_sha256=self.inventories[side].source_sha256,
            tables={table: self.table(rows) for table, rows in self.rows[side].items()},
            category_name_to_label={'automobile': 'car', 'walker': 'pedestrian'}, category_policy_ref='toy/policy-v1',
        ) for side in SIDES}

    def inventory(self, side):
        first, second = SAMPLES[side]
        rows = [dict(sample_token=first, token=f'{side}-{unit}', instance_token=unit, category_token=category(side),
                     translation=centre, size=(1., 4., 2.), rotation=QUATERNION)
                for unit, centre in (('actual-match', (12., 13., 14.)), ('missed-by-both', (30., 40., 14.)))]
        raw = json.dumps(rows).encode()
        path = self.root / f'{side}-annotations.json'
        path.write_bytes(raw)
        pin = sha256(raw).hexdigest()
        coverage = {sample: CoverageClaim(PLAN, sample, side, pin, count, f'{side}/coverage/{sample}')
                    for sample, count in ((first, 2), (second, 0))}
        return read_annotation_inventory(path=path, plan_ref=PLAN, side=side, frame_refs=(first, second),
                                         source_sha256=pin, coverage=coverage,
                                         limits=AnnotationLimits(4096, 1024, 20, 20, chunk_bytes=43))

    def table(self, data):
        path = self.root / f'table-{self.file_count}.json'
        self.file_count += 1
        raw = data if type(data) is bytes else json.dumps(data).encode()
        path.write_bytes(raw)
        return PinnedMetadataTable(path=path, sha256=sha256(raw).hexdigest(), max_bytes=4096,
                                   max_record_bytes=1024, max_records=32)

    def with_table(self, name, table, side='ground'):
        sources = self.sources[side]
        return replace(sources, tables=dict(sources.tables) | {name: table})

    def load(self, side='ground', **overrides):
        args = dict(plan=self.plan, frames=self.frames, side=side, nominal_timestamps_us=self.times,
                    sources=self.sources[side])
        return load_evaluation_metadata(**(args | overrides))

    def test_keyframes_follow_pinned_lidar_foreign_keys_and_keep_plan_order(self):
        for side in SIDES:
            with self.subTest(side=side):
                loaded = self.load(side)
                self.assertEqual(tuple(loaded.keyframes), LOGICAL)
                first, second = loaded.keyframes.values()
                self.assertEqual((first.binding, first.side, first.sample_ref, first.annotation_sample_ref, first.timestamp_us),
                                 (self.pairs[0].binding, side, LOGICAL[0], SAMPLES[side][0], TIMES[0]))
                self.assertEqual(first.lidar_to_ego.translation_m, CALIBRATION[side])
                self.assertEqual(first.ego_to_world.translation_m, EGO[side])
                self.assertEqual(second.ego_to_world.translation_m, (50., 5., 0.))
                for table in ('sample', 'sample_data', 'sensor', 'calibrated_sensor', 'ego_pose'):
                    self.assertIn(self.sources[side].tables[table].sha256, first.evidence_ref)
                self.assertIn('top-1', first.evidence_ref)
                self.assertIn('pose-1', first.evidence_ref)

    def test_missing_lidar_keyframe_is_unknown_even_if_other_sample_has_same_time(self):
        rows = [row for row in self.rows['ground']['sample_data'] if row['token'] != 'top-1']
        loaded = self.load(sources=self.with_table('sample_data', self.table(rows)))
        self.assertEqual(tuple(loaded.keyframes), LOGICAL)
        self.assertIsNone(loaded.keyframes[LOGICAL[0]])
        self.assertIsNotNone(loaded.keyframes[LOGICAL[1]])

    def test_duplicate_keyframe_or_duplicate_off_plan_token_cannot_supply_prefix(self):
        rows = self.rows['ground']['sample_data']
        for extra in (rows[3] | {'token': 'top-duplicate'}, rows[-1]):
            with self.subTest(extra=extra['token']), self.assertRaises(ValueError):
                self.load(sources=self.with_table('sample_data', self.table(rows + [extra])))

    def test_planned_sample_and_every_selected_pose_timestamp_must_match(self):
        for table, token, patch in (
            ('sample', SAMPLES['ground'][0], {'scene_token': 'other-scene'}),
            ('sample', SAMPLES['ground'][0], {'timestamp': TIMES[0]+1}),
            ('sample_data', 'top-1', {'timestamp': TIMES[0]+1}),
            ('sample_data', 'top-1', {'is_key_frame': 1}),
            ('ego_pose', 'pose-1', {'timestamp': float(TIMES[0])}),
        ):
            with self.subTest(table=table, patch=patch), self.assertRaises(ValueError):
                rows = [row | patch if row['token'] == token else row for row in self.rows['ground'][table]]
                self.load(sources=self.with_table(table, self.table(rows)))

    def test_dangling_planned_keys_do_not_fall_back_to_other_transforms(self):
        for table, token in (('sample', SAMPLES['ground'][0]), ('sensor', 'top'),
                             ('calibrated_sensor', 'cal-top'), ('ego_pose', 'pose-1')):
            with self.subTest(table=table), self.assertRaises(ValueError):
                rows = [row for row in self.rows['ground'][table] if row['token'] != token]
                self.load(sources=self.with_table(table, self.table(rows)))

    def test_invalid_rotation_translation_and_lidar_modality_are_not_usable(self):
        for table, token, patch in (
            ('ego_pose', 'pose-1', {'rotation': (0., 0., 0., 0.)}),
            ('calibrated_sensor', 'cal-top', {'translation': (1., 2., True)}),
            ('sensor', 'top', {'modality': 'CAM'}),
        ):
            with self.subTest(table=table, patch=patch), self.assertRaises(ValueError):
                rows = [row | patch if row['token'] == token else row for row in self.rows['ground'][table]]
                self.load(sources=self.with_table(table, self.table(rows)))

    def test_full_file_sha_covers_off_plan_suffix(self):
        name = 'sample_data'
        original = self.sources['ground'].tables[name]
        rows = deepcopy(self.rows['ground'][name])
        rows[-1]['extra'] = 'changed only outside the plan'
        variant = self.table(rows)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.load(sources=self.with_table(name, replace(variant, sha256=original.sha256)))
        original_evidence = self.load().keyframes[LOGICAL[0]].evidence_ref
        pinned_evidence = self.load(sources=self.with_table(name, variant)).keyframes[LOGICAL[0]].evidence_ref
        self.assertNotEqual(original_evidence, pinned_evidence)
        self.assertIn(variant.sha256, pinned_evidence)

    def test_table_limits_and_valid_array_closure_apply_after_selected_rows(self):
        name = 'sample_data'
        rows = self.rows['ground'][name]
        raw = json.dumps(rows).encode()
        valid = self.table(raw)
        with_big_unused = self.table(rows[:-1] + [rows[-1] | {'padding': 'x'*400}])
        for spec in (replace(valid, max_bytes=len(raw)-1), replace(valid, max_records=len(rows)-1),
                     replace(with_big_unused, max_record_bytes=350), self.table(raw[:-1]), self.table(raw + b'{}')):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                self.load(sources=self.with_table(name, spec))

    def test_category_table_uses_exact_names_and_explicit_policy_not_implicit_alias(self):
        for side in SIDES:
            with self.subTest(side=side):
                mapped = self.load(side).categories
                self.assertEqual(dict(mapped.by_token), {category(side): 'car', f'{side}-walker': 'pedestrian'})
                self.assertNotIn(f'{side}-truck', mapped.by_token)
                self.assertIn(self.sources[side].tables['category'].sha256, mapped.evidence_ref)
                self.assertIn('toy/policy-v1', mapped.evidence_ref)
        changed = replace(self.sources['ground'], category_name_to_label={'automobile': 'bicycle', 'walker': 'pedestrian'})
        normal = self.load().categories
        different = self.load(sources=changed).categories
        self.assertEqual(different.by_token[category('ground')], 'bicycle')
        self.assertNotEqual(normal.evidence_ref, different.evidence_ref)

    def test_unresolved_policy_and_ambiguous_category_table_are_rejected(self):
        name = 'category'
        rows = self.rows['ground'][name]
        cases = (rows + [rows[0]], rows + [rows[0] | {'token': 'other-auto-token'}], [rows[0], rows[2]])
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.load(sources=self.with_table(name, self.table(case)))

    def test_sources_bind_plan_scope_side_annotation_pin_and_frozen_graph(self):
        g = self.sources['ground']
        for sources in (self.sources['aerial'], replace(g, plan_ref='old-plan'), replace(g, identity_scope_ref='other-release'),
                        replace(g, annotation_sha256=self.sources['aerial'].annotation_sha256),
                        replace(g, tables={k: v for k, v in g.tables.items() if k != 'category'})):
            with self.subTest(sources=sources), self.assertRaises(ValueError):
                self.load(sources=sources)
        changed = replace(self.pairs[0], binding=replace(self.pairs[0].binding, graph_ref='wrong-graph'))
        for overrides in (dict(plan=replace(self.plan, frames=(changed, self.pairs[1]))),
                          dict(nominal_timestamps_us={LOGICAL[0]: TIMES[0]})):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.load(**overrides)

    def test_metadata_feeds_projection_without_defining_shared_truth_from_links(self):
        raw = dict(sample_token=LOGICAL[0], native_frame_id='toy-native-1', nominal_timestamp_us=TIMES[0],
                   ground=[{'id': G_ID, 'class': 'car', 'box7_lidar': [*LOCAL['ground'], 1., 4., 2., -pi/2]}],
                   aerial=[{'id': A_ID, 'class': 'car', 'box7_lidar': [*LOCAL['aerial'], 1., 4., 2., -pi/2]}],
                   legal_edges=[[0, 0, 0.]])

        def project(side, loaded):
            return project_evaluation_side(pair=self.pairs[0], frame=self.frames[0], side=side, snapshot_frame=raw,
                                           inventory=self.inventories[side], pose=loaded.keyframes[LOGICAL[0]],
                                           categories=loaded.categories, prediction_encoding=LEGACY_LIDAR_BOX7)

        def assemble(ground):
            return assemble_common_references(plan=self.plan, frames=self.frames,
                                              ground_inventory=self.inventories['ground'], aerial_inventory=self.inventories['aerial'],
                                              ground_projections=ground,
                                              aerial_projections={LOGICAL[0]: project('aerial', self.load('aerial'))})[LOGICAL[0]].payload

        ground = project('ground', self.load())
        box = ground.annotation_boxes['ground-actual-match']
        self.assertEqual((box.x_m, box.y_m), (2., 3.))
        result = assemble({LOGICAL[0]: ground})
        self.assertEqual(result['ground_links'][G_ID]['unit'], 'actual-match')
        self.assertEqual(result['aerial_links'][A_ID]['unit'], 'actual-match')
        shared = (('actual-match', 'actual-match'), ('missed-by-both', 'missed-by-both'))
        self.assertEqual(result['truth_pairs'], shared)
        unmapped = replace(self.sources['ground'], category_name_to_label={'walker': 'pedestrian'})
        with self.assertRaisesRegex(ValueError, 'unmapped annotation category'):
            project('ground', self.load(sources=unmapped))

        rows = [row for row in self.rows['ground']['sample_data'] if row['token'] != 'top-1']
        missing = self.load(sources=self.with_table('sample_data', self.table(rows)))
        self.assertIsNone(project('ground', missing))
        self.assertEqual(assemble({})['ground_links'], {})
        self.assertEqual(assemble({})['truth_pairs'], shared)


if __name__ == '__main__':
    unittest.main(verbosity=2)
