"""Synthetic post-publication R-E scoring; no real frames or annotations."""
from dataclasses import asdict, replace
import unittest

from experiments_real.ch3_relation.relation_gate import apply_relation_gate
from experiments_real.ch3_relation.search_near_optimal import search_near_optimal
from tools.thesis_analysis.offline_endpoint_truth_reference import (
    CompleteTruthClaim, EndpointClaim, ReferenceBinding, SCHEMA,
)

from experiments_real.ch3_relation.paired_evaluation import (
    CommonReference, PairCounts, PlannedFrame, PublishedMatching, score_plan,
)


PLAN = 'synthetic-re-plan'
BASE = ((0, 0), (1, 1), (2, 2))
SWAP = ((0, 1), (1, 0), (2, 2))
TRUTH = (('G0', 'A0'), ('G1', 'A1'), ('G3', 'A3'), ('G-missed', 'A-missed'))


class PairedEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.frame = PlannedFrame(
            frame_ref='f0', ground=('g0', 'g1', 'g2', 'g3'), aerial=('a0', 'a1', 'a2', 'a3'),
            legal_edges=tuple((i, j, 2.) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2))),
            reject_ground_m=1., reject_aerial_m=2., truth_evidence_ref='independent/f0/v1')
        self.empty = PlannedFrame(
            frame_ref='f1', ground=(), aerial=(), legal_edges=(),
            reject_ground_m=1., reject_aerial_m=2., truth_evidence_ref='independent/f1/v1')

    def publish(self, frame, arm, pairs):
        return PublishedMatching(PLAN, frame.frame_ref, frame.graph_ref, arm, pairs)

    def publications(self):
        return self.publish(self.frame, 'baseline', BASE), self.publish(self.frame, 'relation', SWAP)

    def reference(self, frame, *, truth=TRUTH, omit=(), unproved=(), trust_truth=True):
        binding = ReferenceBinding(PLAN, frame.frame_ref, frame.graph_ref, frame.truth_evidence_ref)
        payload = dict(schema=SCHEMA, binding=asdict(binding), truth_pairs=truth,
                       ground_links={}, aerial_links={})
        units = {'g0': 'G0', 'g1': 'G1', 'g2': None, 'g3': 'G3',
                 'a0': 'A1', 'a1': 'A0', 'a2': 'A2', 'a3': 'A3'}
        evidence = {}
        for side in ('ground', 'aerial'):
            for endpoint in getattr(frame, side):
                if endpoint in omit:
                    continue
                unit = units[endpoint]
                state = 'no_link' if unit is None else 'linked'
                locator = f'independent/{frame.frame_ref}/{side}/{endpoint}'
                row = dict(state=state, evidence_ref=locator)
                if unit is not None:
                    row['unit'] = unit
                payload[f'{side}_links'][endpoint] = row
                if endpoint not in unproved:
                    evidence[locator] = EndpointClaim(binding, side, endpoint, state, unit)
        claim = CompleteTruthClaim(binding, truth) if trust_truth else None
        return CommonReference(payload, evidence, claim)

    def score(self, frames, publications, references):
        return score_plan(plan_ref=PLAN, frames=frames, publications=publications, references=references)

    def test_frozen_gate_output_counts_no_link_fp_and_out_of_graph_fn(self):
        frame = self.frame
        graph = dict(n_ground=4, n_aerial=4, legal_edges=frame.legal_edges,
                     reject_ground_m=1., reject_aerial_m=2., baseline_pairs=BASE, epsilon_m=0.)
        search = search_near_optimal(**graph, max_candidates=8, max_nodes=128)
        decision = apply_relation_gate(
            **graph, cover=search.cover, geometry_qualified=True, scale_m=8., q_min=3, margin=0.,
            ground_distances={(0, 1): 5., (0, 2): 6., (1, 2): 9.},
            aerial_distances={(0, 1): 5., (0, 2): 9., (1, 2): 6.})
        self.assertEqual(decision.selected, SWAP)
        # Build both frozen publications before supplying independent ground truth.
        publications = self.publish(frame, 'baseline', BASE), self.publish(frame, 'relation', decision.selected)
        result = self.score((frame,), publications, {'f0': self.reference(frame)})
        row, = result.frames
        self.assertEqual(row.gt_total, 4)
        # G3/A3 have no legal edge; the fourth true pair has no predicted endpoints.
        # The selected g2/a2 edge contains a certified no-link endpoint and stays an FP.
        self.assertEqual(row.baseline.counts, PairCounts(0, 3, 4))
        self.assertEqual(row.relation.counts, PairCounts(2, 1, 2))
        self.assertEqual(result.delta_counts, (2, -2, -2))
        self.assertEqual(result.delta_micro_f1, 4. / 7.)

    def test_full_plan_micro_uses_total_counts_and_keeps_planned_order(self):
        other = self.empty
        pub = self.publications() + tuple(self.publish(other, arm, ()) for arm in ('baseline', 'relation'))
        refs = {'f0': self.reference(self.frame), 'f1': self.reference(other, truth=(('Gx', 'Ax'),))}
        result = self.score((other, self.frame), pub, refs)
        self.assertEqual(tuple(row.frame_ref for row in result.frames), ('f1', 'f0'))
        self.assertEqual(result.baseline_total, PairCounts(0, 3, 5))
        self.assertEqual(result.relation_total, PairCounts(2, 1, 3))
        self.assertEqual(result.relation_total.f1, .5)
        self.assertEqual(result.delta_micro_f1, .5)

    def test_a_missing_publication_is_not_a_published_empty_matching(self):
        frame = self.empty
        pub = (self.publish(frame, 'baseline', ()),)
        ref = self.reference(frame, truth=(('Gx', 'Ax'),))
        result = self.score((frame,), pub, {'f1': ref})
        self.assertEqual(result.frames[0].baseline.counts, PairCounts(0, 0, 1))
        self.assertEqual(result.frames[0].relation.status, 'not_published')
        self.assertIsNone(result.frames[0].relation.counts)
        self.assertEqual(result.baseline_total, PairCounts(0, 0, 1))
        self.assertIsNone(result.relation_total)
        self.assertIsNone(result.delta_counts)
        self.assertIsNone(result.delta_micro_f1)

    def test_same_frozen_edges_do_not_fill_a_missing_reference(self):
        pub = self.publish(self.frame, 'baseline', BASE), self.publish(self.frame, 'relation', BASE)
        result = self.score((self.frame, self.empty), pub, {})
        for arm in (result.frames[0].baseline, result.frames[0].relation):
            self.assertEqual(arm.status, 'reference_missing')
            self.assertIsNone(arm.counts)
        self.assertEqual(result.frames[1].baseline.status, 'not_published')
        self.assertEqual(result.frames[1].relation.status, 'not_published')
        self.assertIsNone(result.delta_counts)

    def test_a_scored_pair_cannot_stand_in_for_a_missing_planned_pair(self):
        result = self.score((self.frame, self.empty), self.publications(), {'f0': self.reference(self.frame)})
        self.assertEqual(result.frames[0].relation.counts, PairCounts(2, 1, 2))
        self.assertIsNone(result.baseline_total)
        self.assertIsNone(result.relation_total)
        self.assertIsNone(result.delta_counts)
        self.assertIsNone(result.delta_micro_f1)

    def test_an_isolated_unselected_unknown_endpoint_blocks_both_scores(self):
        for params in (dict(omit=('g3',)), dict(unproved=('g3',))):
            with self.subTest(params=params):
                ref = self.reference(self.frame, **params)
                result = self.score((self.frame,), self.publications(), {'f0': ref})
                row, = result.frames
                self.assertEqual(row.gt_total, 4)
                self.assertEqual(row.unknown_endpoints, frozenset({('ground', 'g3')}))
                self.assertEqual(row.baseline.status, 'reference_unqualified')
                self.assertIsNone(row.baseline.counts)
                self.assertIsNone(row.relation.counts)
                self.assertIsNone(result.delta_counts)

    def test_a_claimed_complete_denominator_requires_a_matching_independent_claim(self):
        ref = self.reference(self.frame, trust_truth=False)
        wrong = CompleteTruthClaim(ReferenceBinding(PLAN, 'f0', self.frame.graph_ref,
                                                    self.frame.truth_evidence_ref),
                                   (*TRUTH[:-1], ('G-other', 'A-other')))
        for reference in (ref, replace(ref, complete_truth=wrong)):
            with self.subTest(reference=reference):
                result = self.score((self.frame,), self.publications(), {'f0': reference})
                row, = result.frames
                self.assertIsNone(row.gt_total)
                self.assertEqual(row.unknown_endpoints, frozenset())
                self.assertEqual(row.relation.status, 'reference_unqualified')
                self.assertIsNone(result.delta_counts)

    def test_a_reference_from_another_plan_does_not_score_the_same_graph(self):
        ref = self.reference(self.frame)
        other_payload = dict(ref.payload, binding=dict(ref.payload['binding'], protocol_ref='history-plan'))
        result = self.score((self.frame,), self.publications(), {'f0': replace(ref, payload=other_payload)})
        self.assertEqual(result.frames[0].baseline.status, 'reference_unqualified')
        self.assertIsNone(result.baseline_total)

    def test_conflicting_certified_links_leave_the_frame_invalid_without_dropping_it(self):
        ref = self.reference(self.frame)
        ground = dict(ref.payload['ground_links'])
        ground['g1'] = dict(ground['g1'], unit='G0')
        locator = ground['g1']['evidence_ref']
        evidence = dict(ref.evidence)
        evidence[locator] = replace(evidence[locator], unit='G0')
        bad = replace(ref, payload=dict(ref.payload, ground_links=ground), evidence=evidence)
        pub = self.publications() + (self.publish(self.empty, 'baseline', ()),)
        result = self.score((self.frame, self.empty), pub,
                            {'f0': bad, 'f1': self.reference(self.empty, truth=())})
        conflict, good = result.frames
        self.assertEqual(conflict.baseline.status, 'reference_invalid')
        self.assertEqual(conflict.relation.status, 'reference_invalid')
        self.assertIsNone(conflict.baseline.counts)
        self.assertIsNone(conflict.unknown_endpoints)
        self.assertEqual(good.baseline.counts, PairCounts(0, 0, 0))
        self.assertIsNone(result.baseline_total)

    def test_a_reference_alone_is_not_an_evaluation(self):
        result = self.score((self.frame,), (), {'f0': self.reference(self.frame)})
        row, = result.frames
        self.assertEqual(row.baseline.status, 'not_published')
        self.assertEqual(row.relation.status, 'not_published')
        self.assertIsNone(row.gt_total)
        self.assertIsNone(row.unknown_endpoints)
        self.assertIsNone(result.baseline_total)

    def test_qualified_zero_counts_have_an_undefined_ratio_not_missing_scores(self):
        frame = self.empty
        publications = tuple(self.publish(frame, arm, ()) for arm in ('baseline', 'relation'))
        result = self.score((frame,), publications, {'f1': self.reference(frame, truth=())})
        self.assertEqual(result.frames[0].baseline.status, 'scored')
        self.assertEqual(result.baseline_total, PairCounts(0, 0, 0))
        self.assertIsNone(result.baseline_total.f1)
        self.assertEqual(result.delta_counts, (0, 0, 0))
        self.assertIsNone(result.delta_micro_f1)

    def test_defined_zero_against_undefined_still_has_no_micro_f1_difference(self):
        pub = self.publish(self.frame, 'baseline', ()), self.publish(self.frame, 'relation', ((2, 2),))
        result = self.score((self.frame,), pub, {'f0': self.reference(self.frame, truth=())})
        self.assertEqual(result.delta_counts, (0, 1, 0))
        self.assertEqual(result.relation_total.f1, 0.)
        self.assertIsNone(result.delta_micro_f1)

    def test_graph_projection_rejects_mutable_or_invalid_inputs(self):
        frame = self.frame
        for changes in (dict(ground=list(frame.ground)), dict(ground=('g0', 'g0', 'g2', 'g3')),
                        dict(legal_edges=(*frame.legal_edges, (0, 0, 3.))),
                        dict(legal_edges=((False, 0, 2.),)), dict(legal_edges=((0, 4, 2.),)),
                        dict(legal_edges=((0, 0, float('nan')),)), dict(reject_ground_m=-1.)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(frame, **changes)

    def test_a_publication_cannot_be_rebound_to_reordered_indices_or_changed_costs(self):
        frame = self.frame
        published = self.publications()
        for changed in (replace(frame, ground=('g1', 'g0', 'g2', 'g3')),
                        replace(frame, legal_edges=((0, 0, 2.25), *frame.legal_edges[1:])),
                        replace(frame, reject_aerial_m=1.5)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.score((changed,), published, {})

    def test_off_graph_and_noninjective_publications_are_rejected_before_scoring(self):
        for wrong in (((3, 3),), ((0, 0), (0, 1)), ((0, 1), (1, 1)), ((False, 1),)):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                pub = self.publish(self.frame, 'baseline', wrong)
                self.score((self.frame,), (pub,), {'f0': self.reference(self.frame)})

    def test_duplicates_and_off_plan_publications_cannot_change_the_population(self):
        baseline, relation = self.publications()
        invalid = ((), (self.frame, self.frame))
        for frames in invalid:
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                self.score(frames, (), {})
        for bad in (baseline, replace(relation, plan_ref='other-plan'),
                    replace(relation, frame_ref='out-of-plan'), replace(relation, arm='history')):
            with self.subTest(publication=bad), self.assertRaises(ValueError):
                self.score((self.frame,), (baseline, bad), {})


if __name__ == '__main__':
    unittest.main(verbosity=2)
