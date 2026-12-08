"""Synthetic, analytic coordinate cases; no stored sensor tables or model I/O."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from math import cos, pi, sin, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments_real.ch3_relation.annotation_inventory import (
    AnnotationLimits, CoverageClaim, FrameInventory, read_annotation_inventory,
)
from experiments_real.ch3_relation.common_reference import FramePair, ReferencePlan, assemble_common_references
from experiments_real.ch3_relation.paired_evaluation import PairCounts, PlannedFrame, score_plan
from experiments_real.ch3_relation.publish_current_graph import (
    PublicationPlan, RelationParameters, load_scoring_inputs, publish_current_graph,
)
from experiments_real.ch3_relation.side_link import link_side
from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding

from experiments_real.ch3_relation.evaluation_projection import (
    LEGACY_LIDAR_BOX7, CategoryMap, LidarKeyframe, RigidTransform, project_evaluation_side,
)


SAMPLE = 'frozen-prediction-sample'
TIMESTAMP = 123456
PLAN = 'synthetic-projection-plan'
VERSION = 'toy/lidar-reference-v1'
SAMPLES = {'ground': 'ground-ann-sample', 'aerial': 'aerial-ann-sample'}
GROUND, AERIAL = 'g-pred', 'a-pred'
UNIT = (1., 0., 0., 0.)
# R_x(90 degrees) R_z(60 degrees), made explicitly in wxyz. The tilt is
# intentional: a world-XY approximation and the legacy local yaw differ.
WORLD_ROT = (sqrt(3/8), sqrt(3/8), -sqrt(1/8), sqrt(1/8))
WORLD_CENTRE = (107., 166., 322.)


def annotation(sample, token, unit, category, centre):
    return dict(sample_token=sample, token=token, instance_token=unit, category_token=category,
                translation=centre, size=(1., 4., 2.), rotation=WORLD_ROT)


class EvaluationProjectionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # (2,3,4) -> calibration (+90 around z, then +(10,20,30))
        # -> (7,22,34) -> ego (+90 around x, then +(100,200,300))
        # -> (107,166,322). The saved ground prediction has bottom z=3.
        self.raw = dict(
            native_frame_id='000017', sample_token=SAMPLE, nominal_timestamp_us=TIMESTAMP,
            ground=[{'id': GROUND, 'class': 'car', 'box7_lidar': [2., 3., 3., 1., 4., 2., -pi/3],
                     'world_center_m': WORLD_CENTRE}],
            aerial=[{'id': AERIAL, 'class': 'car', 'box7_lidar': [107., 166., 321., 1., 4., 2., -5*pi/6],
                     'world_center_m': WORLD_CENTRE}],
            legal_edges=[[0, 0, 0.]],
        )
        self.frame = PlannedFrame(SAMPLE, (GROUND,), (AERIAL,), ((0, 0, 0.),), 1., 1., VERSION)
        binding = ReferenceBinding(PLAN, SAMPLE, self.frame.graph_ref, VERSION)
        self.pair = FramePair(binding, SAMPLES['ground'], SAMPLES['aerial'])
        self.identity = RigidTransform(UNIT, (0., 0., 0.))
        s = sqrt(.5)
        self.poses = {
            'ground': LidarKeyframe(binding, 'ground', SAMPLE, SAMPLES['ground'], TIMESTAMP,
                                    RigidTransform((s, 0., 0., s), (10., 20., 30.)),
                                    RigidTransform((s, s, 0., 0.), (100., 200., 300.)), 'toy/pose/ground'),
            'aerial': LidarKeyframe(binding, 'aerial', SAMPLE, SAMPLES['aerial'], TIMESTAMP,
                                    self.identity, self.identity, 'toy/pose/aerial'),
        }
        self.classes = CategoryMap({'category-car': 'car', 'category-bicycle': 'bicycle'}, 'toy/categories')

    def inventory(self, side):
        sample = SAMPLES[side]
        raw = json.dumps([annotation(sample, f'{side}-car', 'shared-car', 'category-car', WORLD_CENTRE),
                          annotation(sample, f'{side}-miss', 'shared-missed', 'category-bicycle', (115., 166., 322.))]
                         ).encode()
        path = self.root / f'{side}-ann.json'
        path.write_bytes(raw)
        pin = sha256(raw).hexdigest()
        return read_annotation_inventory(path=path, plan_ref=PLAN, side=side, frame_refs=(sample,),
                                         source_sha256=pin,
                                         coverage={sample: CoverageClaim(PLAN, sample, side, pin, 2, f'toy/{side}/coverage')},
                                         limits=AnnotationLimits(4096, 1024, 8, 8, chunk_bytes=37))

    def project(self, side='ground', **changes):
        args = dict(pair=self.pair, frame=self.frame, side=side, snapshot_frame=self.raw,
                    inventory=self.inventory(side), pose=self.poses[side], categories=self.classes,
                    prediction_encoding=LEGACY_LIDAR_BOX7)
        return project_evaluation_side(**(args | changes))

    def test_legacy_detection_uses_width_then_length_clockwise_and_xy_ignores_bottom_z(self):
        raw = deepcopy(self.raw)
        raw['ground'][0]['box7_lidar'][2] = -100.  # Not the z of an annotation centre.
        p = self.project(snapshot_frame=raw).prediction_boxes[GROUND]
        self.assertEqual((p.x_m, p.y_m, p.size_x_m, p.size_y_m, p.yaw_rad), (2., 3., 1., 4., pi/3))

    def test_annotation_uses_inverse_calibration_after_inverse_ego_with_no_height_shift(self):
        projected = self.project()
        car = projected.annotation_boxes['ground-car']
        self.assertAlmostEqual(car.x_m, 2., places=12)
        self.assertAlmostEqual(car.y_m, 3., places=12)
        self.assertAlmostEqual(car.yaw_rad, pi/3, places=12)
        self.assertEqual((car.size_x_m, car.size_y_m, car.label), (1., 4., 'car'))
        links = link_side(endpoint_ids=(GROUND,), frame=self.inventory('ground').frames[0],
                          prediction_boxes=projected.prediction_boxes, annotation_boxes=projected.annotation_boxes,
                          min_iou=.75)
        self.assertEqual(links[0].instance_token, 'shared-car')
        self.assertAlmostEqual(links[0].iou, 1., places=12)

    def test_tilted_annotation_uses_converter_yaw_not_azimuth_of_rotated_length_axis(self):
        inv = self.inventory('ground')
        stored = inv.frames[0]
        car, missed = stored.annotations
        # R_x(60 degrees) R_z(45 degrees): converter yaw is 45 degrees;
        # projected forward-axis azimuth is atan(1/2), not 45 degrees.
        c, s = cos(pi/8), sin(pi/8)
        q = (sqrt(3)/2*c, c/2, -s/2, sqrt(3)/2*s)
        pose = replace(self.poses['ground'], lidar_to_ego=self.identity, ego_to_world=self.identity)
        for orientation in (q, tuple(-2*v for v in q)):
            with self.subTest(orientation=orientation):
                frame = replace(stored, annotations=(replace(car, rotation=orientation), missed))
                projected = self.project(inventory=replace(inv, frames=(frame,)), pose=pose)
                self.assertAlmostEqual(projected.annotation_boxes['ground-car'].yaw_rad, 3*pi/4, places=12)

    def test_rejects_an_undefined_legacy_yaw_instead_of_assuming_zero(self):
        inv = self.inventory('ground')
        stored = inv.frames[0]
        s = sqrt(.5)
        singular = replace(stored.annotations[0], rotation=(s, 0., s, 0.))  # R_y(90 degrees)
        frame = replace(stored, annotations=(singular, stored.annotations[1]))
        pose = replace(self.poses['ground'], lidar_to_ego=self.identity, ego_to_world=self.identity)
        with self.assertRaises(ValueError):
            self.project(inventory=replace(inv, frames=(frame,)), pose=pose)

    def test_unknown_class_names_tokens_and_unsupported_aliases_do_not_drop_rows(self):
        raw = deepcopy(self.raw)
        raw['ground'][0]['class'] = 'unknown'
        with self.assertRaises(ValueError):
            self.project(snapshot_frame=raw)
        for categories in ({'category-car': 'car'}, {'category-car': 'car', 'category-bicycle': 'unknown'}):
            with self.subTest(categories=categories), self.assertRaises(ValueError):
                self.project(categories=CategoryMap(categories, 'toy/categories'))

    def test_missing_keyframe_pose_withholds_entire_nonempty_projection(self):
        self.assertIsNone(self.project(pose=None))

    def test_covered_empty_and_no_coverage_do_not_require_an_annotation_transform(self):
        inv = self.inventory('ground')
        stored = inv.frames[0]
        known = replace(stored, observed_count=0, annotations=())
        unknown = FrameInventory(stored.frame_ref, stored.observed_count, None, None)
        self.assertEqual(self.project(inventory=replace(inv, frames=(known,)), pose=None).annotation_boxes, {})
        self.assertIsNone(self.project(inventory=replace(inv, frames=(unknown,)), pose=None).annotation_boxes)

    def test_pose_must_match_prediction_sample_annotation_sample_side_time_and_graph(self):
        pose = self.poses['ground']
        for changes in (dict(side='aerial'), dict(sample_ref='other-prediction'), dict(annotation_sample_ref='other-ann'),
                        dict(timestamp_us=TIMESTAMP + 1), dict(binding=replace(pose.binding, graph_ref='other-graph')),
                        dict(binding=replace(pose.binding, truth_evidence_ref='other-version'))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.project(pose=replace(pose, **changes))

    def test_sources_cannot_be_relabelled_by_position_or_guessed_encoding(self):
        raw = deepcopy(self.raw)
        raw['ground'][0]['id'] = 'other-endpoint'
        inv = self.inventory('ground')
        for changes in (dict(snapshot_frame=raw), dict(snapshot_frame=self.raw | {'legal_edges': []}),
                        dict(prediction_encoding='modern-lwh-ccw'), dict(inventory=replace(inv, side='aerial')),
                        dict(inventory=replace(inv, frames=(replace(inv.frames[0], frame_ref='other-ann'),)))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.project(**changes)

    def test_published_arms_score_with_bilateral_projected_annotation_tables(self):
        snapshot = self.root / 'snapshot.json'
        published = self.root / 'published.json'
        data = json.dumps(dict(schema='re-shared-current-input-v1', release='toy-v1', scene='toy-scene',
                               converted_scene_token='toy-scene-token', roster_sha256='1'*64,
                               source_sha256={'predictions': '2'*64},
                               config=dict(current_cost='world_xy_center_distance_m', legality='equal_saved_class',
                                           reject_cost_m=dict(ground=1., aerial=1.), relation_geometry_qualified=None),
                               edge_columns=['ground_index', 'aerial_index', 'cost_m'], frames=[self.raw])).encode()
        snapshot.write_bytes(data)
        pub_plan = PublicationPlan(PLAN, sha256(data).hexdigest(), (SAMPLE,))
        output_pin = publish_current_graph(snapshot_path=snapshot, plan=pub_plan, out=published, geometry={},
                                           parameters=RelationParameters(0., 2, 16, 1., 1, 0.))
        frames, publications = load_scoring_inputs(snapshot_path=snapshot, plan=pub_plan,
                                                   publication_path=published, publication_sha256=output_pin,
                                                   truth_evidence_refs={SAMPLE: VERSION})
        self.assertEqual(frames, (self.frame,))
        frozen = snapshot.read_bytes()
        self.assertEqual(sha256(frozen).hexdigest(), pub_plan.snapshot_sha256)
        frozen_row = json.loads(frozen)['frames'][0]
        g, a = (self.inventory(side) for side in ('ground', 'aerial'))
        reference_plan = ReferencePlan(PLAN, 'toy-v1/toy-scene/ids', g.source_sha256, a.source_sha256, .75, (self.pair,))
        references = assemble_common_references(
            plan=reference_plan, frames=frames, ground_inventory=g, aerial_inventory=a,
            ground_projections={SAMPLE: self.project(snapshot_frame=frozen_row, inventory=g)},
            aerial_projections={SAMPLE: self.project('aerial', snapshot_frame=frozen_row, inventory=a)},
        )
        score = score_plan(plan_ref=PLAN, frames=frames, publications=publications, references=references)
        self.assertEqual(score.baseline_total, PairCounts(1, 0, 1))
        self.assertEqual(score.relation_total, PairCounts(1, 0, 1))
        self.assertEqual(score.delta_counts, (0, 0, 0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
