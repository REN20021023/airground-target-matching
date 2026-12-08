"""Use only hand-built frames and temporary files to exercise R-E common truth."""
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments_real.ch3_relation.annotation_inventory import (
    AnnotationLimits, CoverageClaim, read_annotation_inventory,
)
from experiments_real.ch3_relation.common_reference import (
    FramePair, ReferencePlan, SideProjection, assemble_common_references,
)
from experiments_real.ch3_relation.paired_evaluation import PairCounts, score_plan
from experiments_real.ch3_relation.publish_current_graph import (
    FrameGeometry, PublicationPlan, RelationParameters, load_scoring_inputs, publish_current_graph,
)
from experiments_real.ch3_relation.side_link import BevBox
from experiments_real.ch3_relation.test_publish_current_graph import encode, prediction_frame
from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding


PLAN = 'toy-common-evaluation'
FRAME_REFS = ('logical-A', 'logical-B')
VERSIONS = dict(zip(FRAME_REFS, ('eval-v1:A', 'eval-v1:B')))
SAMPLES = {'ground': ('g:101', 'g:205'), 'aerial': ('a:41', 'a:46')}
PREDICTED = {
    'ground': (('car', (-1, 0, 0)), ('car', (1, 0, 0)),
               ('pedestrian', (1, 3, 0)), ('bicycle', (5, 5, 0))),
    'aerial': (('car', (0, 1, 0)), ('car', (0, -1, 0)),
               ('pedestrian', (1, 3, 0)), ('bus', (5, 5, 0))),
}
# Annotation tokens differ by side; only scoped instance IDs identify the same object.
ANNOTATED = {
    'ground': (('g-a', 'alpha', 'car', -1, 0), ('g-b', 'beta', 'car', 1, 0),
               ('g-i', 'isolated', 'bicycle', 5, 5), ('g-m', 'missed', 'van', 20, 20)),
    'aerial': (('a-b', 'beta', 'car', 0, 1), ('a-a', 'alpha', 'car', 0, -1),
               ('a-o', 'aerial-only', 'pedestrian', 1, 3),
               ('a-i', 'isolated', 'bicycle', 5, 5), ('a-m', 'missed', 'van', 20, 21)),
}


def box(label, x, y):
    return BevBox(label, x, y, 2., 3., 0.)


class CommonReferenceTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        snapshot_path = self.root / 'prediction.json'
        self.publication = self.root / 'publication.json'
        snapshot = encode(dict(
            schema='re-shared-current-input-v1', release='toy-v1', scene='toy-scene',
            converted_scene_token='toy-token', roster_sha256='1' * 64,
            source_sha256={'predictions': '2' * 64},
            config=dict(current_cost='world_xy_center_distance_m', legality='equal_saved_class',
                        reject_cost_m=dict(ground=1., aerial=2.), relation_geometry_qualified=None),
            edge_columns=['ground_index', 'aerial_index', 'cost_m'],
            frames=[prediction_frame('1', FRAME_REFS[0], 100, **PREDICTED),
                    prediction_frame('2', FRAME_REFS[1], 200)],
        ))
        snapshot_path.write_bytes(snapshot)
        plan = PublicationPlan(PLAN, sha256(snapshot).hexdigest(), FRAME_REFS)

        def distances(side):
            points = [point for _, point in PREDICTED[side]]
            return {(i, j): dist(points[i], points[j]) for i, j in combinations(range(len(points)), 2)}

        geometry = FrameGeometry(plan.snapshot_sha256, FRAME_REFS[0], 'toy/geometry', True,
                                 distances('ground'), distances('aerial'))
        # Publish before creating either annotation table or projection envelope.
        self.publication_pin = publish_current_graph(
            snapshot_path=snapshot_path, plan=plan, parameters=RelationParameters(0., 2, 128, 8., 3, 0.),
            geometry={FRAME_REFS[0]: geometry}, out=self.publication,
        )
        self.frames, self.publications = load_scoring_inputs(
            snapshot_path=snapshot_path, plan=plan, publication_path=self.publication,
            publication_sha256=self.publication_pin, truth_evidence_refs=VERSIONS,
        )
        self.pairs = tuple(FramePair(
            ReferenceBinding(PLAN, frame.frame_ref, frame.graph_ref, frame.truth_evidence_ref),
            SAMPLES['ground'][i], SAMPLES['aerial'][i],
        ) for i, frame in enumerate(self.frames))

    def evaluation_inputs(self, *, missing_coverage=(), empty_ground_second=False):
        inputs = {'frames': self.frames}
        pins = {}
        for side, samples in SAMPLES.items():
            # aerial-only is shared in B but only aerial in A. No ground-side
            # inventory from another sample may make it shared in A.
            second = ((f'{side}-o2', 'aerial-only', 'pedestrian', 8, 8),
                      (f'{side}-m2', 'second-missed', 'van', 22, 22))
            if empty_ground_second and side == 'ground':
                second = ()
            by_sample = (ANNOTATED[side], second)
            raw_rows = []
            for sample, rows in reversed(tuple(zip(samples, by_sample, strict=True))):
                for token, identity, label, x, y in rows:
                    raw_rows.append(dict(sample_token=sample, token=token, instance_token=identity,
                                         category_token=label, translation=[x, y, 0],
                                         size=[2, 3, 2], rotation=[1, 0, 0, 0]))
            raw = encode(raw_rows)
            path = self.root / f'{side}.json'
            path.write_bytes(raw)
            pins[side] = sha256(raw).hexdigest()
            claims = {sample: CoverageClaim(PLAN, sample, side, pins[side], len(rows), f'toy/coverage/{sample}')
                      for sample, rows in zip(samples, by_sample, strict=True)
                      if (side, sample) not in missing_coverage}
            inputs[f'{side}_inventory'] = read_annotation_inventory(
                path=path, plan_ref=PLAN, side=side, frame_refs=samples, source_sha256=pins[side],
                coverage=claims, limits=AnnotationLimits(16384, 1024, 20, 20, chunk_bytes=23),
            )
            projections = {}
            for i, (sample, rows, pair) in enumerate(zip(samples, by_sample, self.pairs, strict=True)):
                detections = PREDICTED[side] if i == 0 else ()
                predictions = {key: box(label, x, y) for key, (label, (x, y, _)) in
                               zip(getattr(self.frames[i], side), detections, strict=True)}
                annotations = None if sample not in claims else {
                    token: box(label, x, y) for token, _, label, x, y in rows
                }
                projections[pair.binding.frame_ref] = SideProjection(
                    pair.binding, side, sample, pins[side], f'toy/projected/{sample}', predictions, annotations,
                )
            inputs[f'{side}_projections'] = projections
        inputs['plan'] = ReferencePlan(PLAN, 'toy-v1/toy-scene/instance-id', pins['ground'], pins['aerial'],
                                       .5, self.pairs)
        return inputs

    def score(self, references):
        return score_plan(plan_ref=PLAN, frames=self.frames, publications=self.publications, references=references)

    def test_published_arms_use_complete_shared_truth_independent_of_detection(self):
        references = assemble_common_references(**self.evaluation_inputs())
        a, b = (references[key] for key in FRAME_REFS)
        self.assertEqual(a.complete_truth.pairs, (('alpha', 'alpha'), ('beta', 'beta'),
                                                 ('isolated', 'isolated'), ('missed', 'missed')))
        self.assertEqual(b.complete_truth.pairs, (('aerial-only', 'aerial-only'), ('second-missed', 'second-missed')))
        # Same-side links include annotations outside the shared truth set;
        # an unmatched prediction is not removed, even if it is isolated.
        self.assertEqual(a.payload['aerial_links'][self.frames[0].aerial[2]]['unit'], 'aerial-only')
        self.assertEqual(a.payload['ground_links'][self.frames[0].ground[3]]['unit'], 'isolated')
        self.assertEqual(a.payload['aerial_links'][self.frames[0].aerial[3]]['state'], 'no_link')
        result = self.score(references)
        self.assertEqual(result.frames[0].unknown_endpoints, frozenset())
        self.assertEqual(result.frames[1].baseline.counts, PairCounts(0, 0, 2))
        self.assertEqual(result.frames[1].relation.counts, PairCounts(0, 0, 2))
        self.assertEqual(result.baseline_total, PairCounts(0, 3, 6))
        self.assertEqual(result.relation_total, PairCounts(2, 1, 4))
        self.assertEqual(result.delta_counts, (2, -2, -2))
        self.assertEqual(result.delta_micro_f1, 4 / 9)
        raw = self.publication.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), self.publication_pin)
        first, second = json.loads(raw)['frames']
        self.assertNotEqual(first['baseline'], first['relation'])
        self.assertEqual((second['baseline'], second['relation']), ([], []))

    def test_missing_either_coverage_keeps_its_endpoints_unknown_and_withholds_totals(self):
        for side, samples in SAMPLES.items():
            with self.subTest(side=side):
                refs = assemble_common_references(**self.evaluation_inputs(missing_coverage={(side, samples[0])}))
                result = self.score(refs)
                first, second = result.frames
                self.assertIsNone(refs[FRAME_REFS[0]].complete_truth)
                self.assertIsNone(first.gt_total)
                self.assertEqual(first.unknown_endpoints, frozenset((side, key) for key in getattr(self.frames[0], side)))
                self.assertEqual((first.baseline.status, first.relation.status), ('reference_unqualified',) * 2)
                self.assertEqual(second.baseline.counts, PairCounts(0, 0, 2))
                self.assertEqual((result.baseline_total, result.relation_total, result.delta_counts), (None,) * 3)

    def test_covered_empty_side_is_not_the_same_as_uncovered_zero_rows(self):
        known = self.score(assemble_common_references(**self.evaluation_inputs(empty_ground_second=True)))
        self.assertEqual(known.frames[1].gt_total, 0)
        self.assertEqual(known.frames[1].baseline.counts, PairCounts(0, 0, 0))
        self.assertIsNone(known.frames[1].baseline.counts.f1)
        unknown = self.score(assemble_common_references(**self.evaluation_inputs(
            empty_ground_second=True, missing_coverage={('ground', SAMPLES['ground'][1])},
        )))
        self.assertIsNone(unknown.frames[1].gt_total)
        self.assertEqual(unknown.frames[1].baseline.status, 'reference_unqualified')
        self.assertIsNone(unknown.baseline_total)

    def test_missing_projection_withholds_links_but_never_shrinks_truth(self):
        inputs = self.evaluation_inputs()
        inputs['ground_projections'].clear()
        result = self.score(assemble_common_references(**inputs))
        self.assertEqual(result.frames[0].gt_total, 4)
        self.assertEqual(result.frames[0].baseline.status, 'reference_unqualified')
        self.assertEqual(result.frames[0].unknown_endpoints, frozenset(('ground', key) for key in self.frames[0].ground))
        # No predicted endpoint exists on the second ground side, so no link is needed.
        self.assertEqual(result.frames[1].baseline.counts, PairCounts(0, 0, 2))
        self.assertIsNone(result.delta_counts)

    def test_a_side_only_annotation_cannot_be_removed_from_the_link_input(self):
        inputs = self.evaluation_inputs()
        projections = inputs['aerial_projections']
        first = projections[FRAME_REFS[0]]
        cropped = {key: val for key, val in first.annotation_boxes.items() if key != 'a-o'}
        projections[FRAME_REFS[0]] = replace(first, annotation_boxes=cropped)
        with self.assertRaises(ValueError):
            assemble_common_references(**inputs)

    def test_inventory_must_match_the_independent_plan_side_source_and_sample_order(self):
        inputs = self.evaluation_inputs()
        ground = inputs['ground_inventory']
        for changes in (dict(plan_ref='another-plan'), dict(side='aerial'), dict(source_sha256='0' * 64),
                        dict(frames=ground.frames[::-1]), dict(frames=ground.frames[:1])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                assemble_common_references(**(inputs | {'ground_inventory': replace(ground, **changes)}))

    def test_same_endpoint_ids_do_not_permit_rebinding_graph_or_truth_version(self):
        inputs = self.evaluation_inputs()
        a, b = self.frames
        for changed in (replace(a, reject_ground_m=1.25), replace(a, truth_evidence_ref='different-version')):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                assemble_common_references(**(inputs | {'frames': (changed, b)}))
        with self.assertRaises(ValueError):
            assemble_common_references(**(inputs | {'frames': (b, a)}))

    def test_projection_cannot_be_reused_from_a_different_binding_or_sample(self):
        inputs = self.evaluation_inputs()
        projections = inputs['ground_projections']
        a, b = FRAME_REFS
        first = projections[a]
        wrong = (dict(side='aerial'), dict(sample_ref=SAMPLES['ground'][1]), dict(source_sha256='0' * 64),
                 dict(binding=replace(first.binding, protocol_ref='other-plan')),
                 dict(binding=replace(first.binding, frame_ref=b)),
                 dict(binding=replace(first.binding, graph_ref=self.frames[1].graph_ref)),
                 dict(binding=replace(first.binding, truth_evidence_ref=VERSIONS[b])))
        for changes in wrong:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                projections[a] = replace(first, **changes)
                assemble_common_references(**inputs)

    def test_two_logical_frames_cannot_reuse_one_side_sample(self):
        inputs = self.evaluation_inputs()
        plan = inputs['plan']
        a, b = plan.frames
        ambiguous = replace(plan, frames=(a, replace(b, ground_sample_ref=a.ground_sample_ref)))
        with self.assertRaises(ValueError):
            assemble_common_references(**(inputs | {'plan': ambiguous}))

    def test_thinned_covered_inventory_cannot_certify_truth_without_projections(self):
        inputs = self.evaluation_inputs()
        ground = inputs['ground_inventory']
        first, second = ground.frames
        inputs['ground_inventory'] = replace(ground, frames=(replace(first, annotations=first.annotations[:-1]), second))
        inputs['ground_projections'].clear()
        with self.assertRaises(ValueError):
            assemble_common_references(**inputs)


if __name__ == '__main__':
    unittest.main(verbosity=2)
