"""Synthetic on-disk R-E handoff. No real scene, annotation or cache input."""
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import combinations
import json
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments_real.ch3_relation.freeze_current_graph import legal_edges
from experiments_real.ch3_relation.paired_evaluation import CommonReference, PairCounts, score_plan
from tools.thesis_analysis.offline_endpoint_truth_reference import (
    CompleteTruthClaim, EndpointClaim, ReferenceBinding, SCHEMA,
)

from experiments_real.ch3_relation.publish_current_graph import (
    FrameGeometry, PinnedGeometryFile, PublicationPlan, RelationParameters,
    load_scoring_inputs, publish_current_graph,
)


FIRST, EMPTY = 'sample_A', 'sample_B'
BASE = [[0, 0], [1, 1], [2, 2]]
SWAP = [[0, 1], [1, 0], [2, 2]]


def encode(value):
    return (json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n').encode()


def prediction_frame(native, token, timestamp, ground=(), aerial=()):
    frame = dict(native_frame_id=native, sample_token=token, nominal_timestamp_us=timestamp)
    for side, items in (('ground', ground), ('aerial', aerial)):
        frame[side] = [dict(id=f'{side}:{token}:{i}', **{'class': label},
                            box7_lidar=[*point[:2], point[2] - 1., 2., 3., 2., 0.],
                            world_center_m=list(point)) for i, (label, point) in enumerate(items)]
    frame['legal_edges'] = legal_edges(frame['ground'], frame['aerial'])
    return frame


def independent_reference(plan_ref, frame):
    binding = ReferenceBinding(plan_ref, frame.frame_ref, frame.graph_ref, frame.truth_evidence_ref)
    if frame.frame_ref == FIRST:
        truth = (('G0', 'A0'), ('G1', 'A1'), ('G3', 'A3'), ('G-missed', 'A-missed'))
        units = {'ground': ('G0', 'G1', None, 'G3'), 'aerial': ('A1', 'A0', 'A2', 'A3')}
    else:
        truth = (('G-only-gt', 'A-only-gt'),)
        units = {'ground': (), 'aerial': ()}
    evidence = {}
    payload = dict(schema=SCHEMA, binding=asdict(binding), truth_pairs=truth)
    for side in ('ground', 'aerial'):
        links = {}
        for endpoint, unit in zip(getattr(frame, side), units[side], strict=True):
            state = 'linked' if unit is not None else 'no_link'
            locator = f'independent/{frame.frame_ref}/{endpoint}'
            links[endpoint] = dict(state=state, evidence_ref=locator)
            if unit is not None:
                links[endpoint]['unit'] = unit
            evidence[locator] = EndpointClaim(binding, side, endpoint, state, unit)
        payload[f'{side}_links'] = links
    return CommonReference(payload, evidence, CompleteTruthClaim(binding, truth))


class PublishCurrentGraphTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.snapshot = self.root / 'frozen.json'
        self.output = self.root / 'published.json'
        # Orthogonal car pairs have tied XY cross-side costs. The pedestrian
        # anchor gives the swapped matching a smaller common 3-D residual.
        ground = [('car', (-1, 0, 0)), ('car', (1, 0, 0)),
                  ('pedestrian', (1, 3, 0)), ('bicycle', (5, 5, 0))]
        aerial = [('car', (0, 1, 0)), ('car', (0, -1, 0)),
                  ('pedestrian', (1, 3, 0)), ('bus', (5, 5, 0))]
        self.payload = dict(
            schema='re-shared-current-input-v1', release='toy', scene='ToyScene',
            converted_scene_token='scene_toy', roster_sha256='1' * 64,
            source_sha256={'prediction-only-source-id': '2' * 64},
            config=dict(current_cost='world_xy_center_distance_m', legality='equal_saved_class',
                        reject_cost_m=dict(ground=1., aerial=2.), relation_geometry_qualified=None),
            edge_columns=['ground_index', 'aerial_index', 'cost_m'],
            frames=[prediction_frame('000123', FIRST, 1_000_000, ground, aerial),
                    prediction_frame('000124', EMPTY, 1_100_000)],
        )
        pin = self.write_snapshot()
        self.plan = PublicationPlan('synthetic-re-publish', pin, (FIRST, EMPTY))
        self.parameters = RelationParameters(epsilon_m=0., max_candidates=2, max_nodes=128,
                                             scale_m=8., q_min=3, margin=0.)

        def distances(rows):
            return {(i, j): dist(rows[i][1], rows[j][1]) for i, j in combinations(range(len(rows)), 2)}

        self.geometry = {FIRST: FrameGeometry(snapshot_sha256=pin, frame_ref=FIRST,
                                             geometry_ref='synthetic/world-centres/3d', qualified=True,
                                             ground_distances=distances(ground), aerial_distances=distances(aerial))}
        self.versions = {FIRST: 'independent/toy/A', EMPTY: 'independent/toy/B'}

    def write_snapshot(self):
        raw = encode(self.payload)
        self.snapshot.write_bytes(raw)
        return sha256(raw).hexdigest()

    def publish(self, **changes):
        args = dict(snapshot_path=self.snapshot, plan=self.plan, parameters=self.parameters,
                    geometry=self.geometry, out=self.output)
        return publish_current_graph(**(args | changes))

    def reopen(self, pin, **changes):
        args = dict(snapshot_path=self.snapshot, plan=self.plan, publication_path=self.output,
                    publication_sha256=pin, truth_evidence_refs=self.versions)
        return load_scoring_inputs(**(args | changes))

    def test_persists_both_arms_and_then_scores_the_original_complete_plan(self):
        pin = self.publish()
        raw = self.output.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), pin)
        ambiguous, empty = json.loads(raw)['frames']
        self.assertEqual((ambiguous['baseline'], ambiguous['relation']), (BASE, SWAP))
        self.assertEqual((ambiguous['candidate_count'], ambiguous['support_size']), (2, 3))
        self.assertEqual(ambiguous['relation_status'], 'relation_selected')
        self.assertEqual((empty['baseline'], empty['relation']), ([], []))
        frames, publications = self.reopen(pin)
        self.assertEqual(tuple(frame.frame_ref for frame in frames), (FIRST, EMPTY))
        not_yet_scored = score_plan(plan_ref=self.plan.plan_ref, frames=frames,
                                    publications=publications, references={})
        self.assertIsNone(not_yet_scored.delta_counts)
        refs = {frame.frame_ref: independent_reference(self.plan.plan_ref, frame) for frame in frames}
        result = score_plan(plan_ref=self.plan.plan_ref, frames=frames, publications=publications, references=refs)
        self.assertEqual(result.baseline_total, PairCounts(0, 3, 5))
        self.assertEqual(result.relation_total, PairCounts(2, 1, 3))
        self.assertEqual(result.delta_counts, (2, -2, -2))
        self.assertEqual(result.delta_micro_f1, .5)
        self.assertEqual(self.output.read_bytes(), raw)

    def test_unverified_anchor_is_not_published_but_certified_empty_output_is(self):
        cases = ((dict(max_candidates=1), 'capacity_exceeded'), (dict(max_nodes=1), 'node_limit'))
        for variant, status in cases:
            with self.subTest(status=status):
                path = self.root / f'{status}.json'
                pin = self.publish(parameters=replace(self.parameters, **variant), out=path)
                unverified, empty = json.loads(path.read_bytes())['frames']
                self.assertEqual(unverified['search_status'], status)
                for key in ('baseline', 'relation', 'candidate_count', 'support_size'):
                    self.assertIsNone(unverified[key])
                self.assertEqual((empty['baseline'], empty['relation']), ([], []))
                frames, publications = self.reopen(pin, publication_path=path)
                refs = {frame.frame_ref: independent_reference(self.plan.plan_ref, frame) for frame in frames}
                result = score_plan(plan_ref=self.plan.plan_ref, frames=frames, publications=publications, references=refs)
                self.assertEqual(result.frames[0].baseline.status, 'not_published')
                self.assertEqual(result.frames[0].relation.status, 'not_published')
                self.assertEqual(result.frames[1].relation.counts, PairCounts(0, 0, 1))
                self.assertIsNone(result.delta_counts)

    def test_missing_geometry_can_publish_the_verified_baseline_without_comparing(self):
        self.publish(geometry={})
        row, _ = json.loads(self.output.read_bytes())['frames']
        self.assertEqual((row['baseline'], row['relation']), (BASE, BASE))
        self.assertEqual(row['relation_status'], 'geometry_unqualified')
        self.assertIsNone(row['support_size'])
        self.assertIsNone(row['gap'])

    def test_out_of_binding_geometry_is_rejected_without_a_publication(self):
        geometry = self.geometry[FIRST]
        for changed in (replace(geometry, snapshot_sha256='0' * 64), replace(geometry, frame_ref=EMPTY)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.publish(geometry={FIRST: changed})
        self.assertFalse(self.output.exists())

    def geometry_document(self):
        geometry = self.geometry[FIRST]
        return dict(schema='re-frame-geometry-v1', plan_ref=self.plan.plan_ref,
                    snapshot_sha256=self.plan.snapshot_sha256, frames=[dict(
                        frame_ref=FIRST, geometry_ref=geometry.geometry_ref,
                        ground_distances_m=[[*pair, d] for pair, d in geometry.ground_distances.items()],
                        aerial_distances_m=[[*pair, d] for pair, d in geometry.aerial_distances.items()],
                    )])

    def write_geometry_file(self, document, *, qualified=(FIRST,)):
        path = self.root / 'geometry.json'
        raw = encode(document)
        path.write_bytes(raw)
        return PinnedGeometryFile(path, sha256(raw).hexdigest(), frozenset(qualified))

    def test_pinned_geometry_file_drives_the_planned_publication(self):
        source = self.write_geometry_file(self.geometry_document())
        pin = self.publish(geometry=source)
        frame, empty = json.loads(self.output.read_bytes())['frames']
        self.assertEqual((frame['baseline'], frame['relation']), (BASE, SWAP))
        self.assertEqual((frame['relation_status'], frame['support_size']), ('relation_selected', 3))
        self.assertEqual(frame['geometry_ref'], f'sha256:{source.sha256}/synthetic/world-centres/3d')
        self.assertEqual((empty['baseline'], empty['relation']), ([], []))
        frames, publications = self.reopen(pin)
        self.assertEqual(tuple(frame.frame_ref for frame in frames), (FIRST, EMPTY))
        self.assertEqual(len(publications), 4)

    def test_missing_geometry_or_qualification_keeps_the_verified_base(self):
        document = self.geometry_document()
        cases = ((document, (), 'unqualified'), (document | {'frames': []}, (FIRST,), 'missing'))
        for rows, qualified, name in cases:
            with self.subTest(case=name):
                path = self.root / f'{name}.json'
                self.publish(geometry=self.write_geometry_file(rows, qualified=qualified), out=path)
                frame = json.loads(path.read_bytes())['frames'][0]
                self.assertEqual((frame['baseline'], frame['relation']), (BASE, BASE))
                self.assertEqual(frame['relation_status'], 'geometry_unqualified')
                self.assertIsNone(frame['support_size'])
                self.assertIsNone(frame['gap'])

    def test_geometry_file_checks_the_exact_bytes_before_publication(self):
        source = self.write_geometry_file(self.geometry_document())
        with source.path.open('ab') as file:
            file.write(b' ')
        with self.assertRaises(ValueError):
            self.publish(geometry=source)
        self.assertFalse(self.output.exists())

    def test_repinning_does_not_allow_wrong_plan_snapshot_or_frame(self):
        doc = self.geometry_document()
        row = doc['frames'][0]
        cases = (
            ('plan', doc | {'plan_ref': 'another-plan'}, (FIRST,)),
            ('snapshot', doc | {'snapshot_sha256': '0' * 64}, (FIRST,)),
            ('frame', doc | {'frames': [row | {'frame_ref': 'sample_elsewhere'}]}, (FIRST,)),
            ('duplicate frame', doc | {'frames': [row, row]}, (FIRST,)),
            ('qualification outside plan', doc, ('sample_elsewhere',)),
        )
        for name, changed, qualified in cases:
            with self.subTest(case=name):
                source = self.write_geometry_file(changed, qualified=qualified)
                with self.assertRaises(ValueError):
                    self.publish(geometry=source)
                self.assertFalse(self.output.exists())

    def test_distance_file_cannot_sign_off_its_own_geometry(self):
        document = self.geometry_document()
        document['frames'][0]['qualified'] = True
        source = self.write_geometry_file(document, qualified=())
        with self.assertRaises(ValueError):
            self.publish(geometry=source)
        self.assertFalse(self.output.exists())

    def test_invalid_distances_are_rejected_even_without_qualification(self):
        doc = self.geometry_document()
        row = doc['frames'][0]
        for invalid in ([[0, 4, 1.]], [[1, 0, 1.]], [[False, 1, 1.]], [[0, 1, -1.]],
                        [[0, 1, True]], [[0, 1, 1.], [0, 1, 1.]]):
            with self.subTest(distances=invalid):
                bad = doc | {'frames': [row | {'aerial_distances_m': invalid}]}
                source = self.write_geometry_file(bad, qualified=())
                with self.assertRaises(ValueError):
                    self.publish(geometry=source)
                self.assertFalse(self.output.exists())

    def test_null_distance_is_missing_but_zero_remains_in_support(self):
        doc = self.geometry_document()
        row = doc['frames'][0]
        row['aerial_distances_m'][0] = [0, 1, 0.]
        cases = ((0., 'relation_selected', 3, SWAP), (None, 'insufficient_common_support', 2, BASE))
        for distance, status, support, expected in cases:
            with self.subTest(distance=distance):
                row['ground_distances_m'][0] = [0, 1, distance]
                path = self.root / f'distance-{distance}.json'
                self.publish(geometry=self.write_geometry_file(doc), out=path)
                frame = json.loads(path.read_bytes())['frames'][0]
                self.assertEqual((frame['relation_status'], frame['support_size']), (status, support))
                self.assertEqual((frame['baseline'], frame['relation']), (BASE, expected))

    def test_snapshot_byte_pin_and_preplanned_frame_order_are_both_required(self):
        for changed in (replace(self.plan, snapshot_sha256='0' * 64),
                        replace(self.plan, frame_refs=(FIRST,)), replace(self.plan, frame_refs=(EMPTY, FIRST))):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.publish(plan=changed, geometry={})
        self.assertFalse(self.output.exists())

    def test_inline_evaluation_and_self_qualified_geometry_are_not_snapshot_inputs(self):
        self.payload['frames'][0]['gt_eval_only'] = {'unexpected': 'unused'}
        plan = replace(self.plan, snapshot_sha256=self.write_snapshot())
        with self.assertRaises(ValueError):
            self.publish(plan=plan, geometry={})
        del self.payload['frames'][0]['gt_eval_only']
        self.payload['config']['relation_geometry_qualified'] = True
        plan = replace(self.plan, snapshot_sha256=self.write_snapshot())
        with self.assertRaises(ValueError):
            self.publish(plan=plan, geometry={})
        self.assertFalse(self.output.exists())

    def test_scoring_adapter_cannot_rebind_published_indices_to_a_new_snapshot(self):
        pin = self.publish()
        # Even a change outside the scoring projection changes the whole input pin.
        self.payload['frames'][0]['nominal_timestamp_us'] += 1
        new_plan = replace(self.plan, snapshot_sha256=self.write_snapshot())
        with self.assertRaises(ValueError):
            self.reopen(pin, plan=new_plan)

    def test_scoring_adapter_rejects_missing_rows_even_with_a_new_byte_pin(self):
        pin = self.publish()
        result = json.loads(self.output.read_bytes())
        shortened = self.root / 'shortened.json'
        result['frames'].pop()
        raw = encode(result)
        shortened.write_bytes(raw)
        for changed_pin in (pin, sha256(raw).hexdigest()):
            with self.subTest(pin=changed_pin), self.assertRaises(ValueError):
                self.reopen(changed_pin, publication_path=shortened)

    def test_unverified_slots_cannot_be_read_back_as_empty_publications(self):
        self.publish(parameters=replace(self.parameters, max_nodes=1))
        payload = json.loads(self.output.read_bytes())
        payload['frames'][0].update(baseline=[], relation=[])
        raw = encode(payload)
        changed = self.root / 'false-empty.json'
        changed.write_bytes(raw)
        with self.assertRaises(ValueError):
            self.reopen(sha256(raw).hexdigest(), publication_path=changed)

    def test_existing_publication_is_never_replaced(self):
        self.output.write_bytes(b'existing publication')
        with self.assertRaises(FileExistsError):
            self.publish()
        self.assertEqual(self.output.read_bytes(), b'existing publication')


if __name__ == '__main__':
    unittest.main(verbosity=2)
