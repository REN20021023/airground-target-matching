"""Synthetic R-E tests: a real search cover, hand-specified metre distances."""
from math import nextafter
import unittest

from experiments_real.ch3_relation.relation_gate import apply_relation_gate
from experiments_real.ch3_relation.search_near_optimal import search_near_optimal


BASE = ((0, 0), (1, 1), (2, 2))
SWAP = ((0, 1), (1, 0), (2, 2))
GROUND = {(0, 1): 5., (0, 2): 6., (1, 2): 9.}
SWAPPED = {(0, 1): 5., (0, 2): 9., (1, 2): 6.}


def graph(edges=((0, 0), (0, 1), (1, 0), (1, 1), (2, 2)), *,
          ng=3, na=3, base=BASE, epsilon=0.):
    return dict(n_ground=ng, n_aerial=na, reject_ground_m=1., reject_aerial_m=2.,
                legal_edges=[(i, j, 2.) for i, j in edges], baseline_pairs=base, epsilon_m=epsilon)


def cover(inputs, capacity=32, nodes=200):
    return search_near_optimal(**inputs, max_candidates=capacity, max_nodes=nodes).cover


class RelationGateTest(unittest.TestCase):
    def decide(self, inputs, witness, **options):
        config = dict(ground_distances=GROUND, aerial_distances=SWAPPED,
                      geometry_qualified=True, scale_m=8., q_min=3, margin=0.)
        config.update(options)
        return apply_relation_gate(**inputs, cover=witness, **config)

    def test_better_relation_changes_the_baseline_only_above_the_margin(self):
        inputs = graph()
        witness = cover(inputs)
        # Two of the three distances disagree by 3 m, giving a gap of 1/4.
        out = self.decide(inputs, witness, margin=nextafter(.25, 0.))
        self.assertEqual(out.status, 'relation_selected')
        self.assertEqual(out.selected, SWAP)
        self.assertEqual(out.candidate_count, 2)
        self.assertEqual(out.support, ((0, 1), (0, 2), (1, 2)))
        self.assertEqual(dict(out.residuals), {BASE: .25, SWAP: 0.})
        self.assertEqual(out.gap, .25)

    def test_gap_equal_to_the_margin_retains_the_baseline(self):
        inputs = graph()
        out = self.decide(inputs, cover(inputs), margin=.25)
        self.assertEqual(out.status, 'relation_not_separated')
        self.assertEqual(out.selected, BASE)
        self.assertEqual(out.gap, .25)
        self.assertIsNotNone(out.residuals)

    def test_strict_winner_already_the_baseline_is_confirmation(self):
        inputs = graph()
        out = self.decide(inputs, cover(inputs), aerial_distances=GROUND)
        self.assertEqual(out.status, 'relation_confirmed')
        self.assertEqual(out.selected, BASE)
        self.assertEqual(dict(out.residuals), {BASE: 0., SWAP: .25})

    def test_tied_residuals_do_not_claim_confirmation(self):
        inputs = graph()
        symmetric = {(0, 1): 5., (0, 2): 6., (1, 2): 6.}
        out = self.decide(inputs, cover(inputs), ground_distances=symmetric, aerial_distances=symmetric)
        self.assertEqual(out.status, 'relation_not_separated')
        self.assertEqual(out.selected, BASE)
        self.assertEqual(out.gap, 0.)

    def test_actual_runner_up_not_the_baseline_sets_the_gap(self):
        inputs = graph(((0, 0), (1, 1), (2, 2), (2, 3), (2, 4)), na=5)
        dg = {(0, 1): 3., (0, 2): 4., (1, 2): 5.}
        da = {(0, 1): 3., (0, 2): 5., (1, 2): 6., (0, 3): 4., (1, 3): 5.,
              (0, 4): 4.75, (1, 4): 5.}
        out = self.decide(inputs, cover(inputs), ground_distances=dg, aerial_distances=da,
                          scale_m=1., margin=.25)
        self.assertEqual(out.candidate_count, 3)
        self.assertEqual(out.status, 'relation_not_separated')
        self.assertEqual(out.selected, BASE)
        self.assertEqual(dict(out.residuals)[BASE], 2. / 3.)
        self.assertEqual(out.gap, .25)

    def test_missing_in_one_candidate_removes_that_pair_for_every_candidate(self):
        inputs = graph(((0, 0), (1, 1), (2, 2), (2, 3)), na=4)
        witness = cover(inputs)
        dg = {(0, 1): 3., (0, 2): 4., (1, 2): 5.}
        da = {(0, 1): 3., (0, 2): 6., (1, 2): 8., (0, 3): 4.}
        alternate = ((0, 0), (1, 1), (2, 3))
        for missing in (da, dict(da) | {(1, 3): None}):
            with self.subTest(distances=missing):
                out = self.decide(inputs, witness, ground_distances=dg, aerial_distances=missing,
                                  q_min=2, scale_m=4.)
                self.assertEqual(out.support, ((0, 1), (0, 2)))
                self.assertEqual(dict(out.residuals), {BASE: .25, alternate: 0.})
                self.assertEqual(out.selected, alternate)
                out = self.decide(inputs, witness, ground_distances=dg, aerial_distances=missing)
                self.assertEqual(out.status, 'insufficient_common_support')
                self.assertEqual(out.selected, BASE)
                self.assertEqual(out.support, ((0, 1), (0, 2)))
                self.assertIsNone(out.residuals)
                self.assertIsNone(out.gap)

    def test_empty_candidate_destroys_common_support_without_removing_candidates(self):
        inputs = graph(epsilon=3.)
        out = self.decide(inputs, cover(inputs))
        self.assertEqual(out.status, 'insufficient_common_support')
        self.assertEqual(out.selected, BASE)
        self.assertEqual(out.candidate_count, 14)
        self.assertEqual(out.support, ())
        self.assertIsNone(out.residuals)
        self.assertIsNone(out.gap)

    def test_geometry_qualification_cannot_be_inferred_from_a_perfect_fit(self):
        inputs = graph()
        witness = cover(inputs)
        for flag in (False, None):
            with self.subTest(flag=flag):
                out = self.decide(inputs, witness, geometry_qualified=flag)
                self.assertEqual(out.status, 'geometry_unqualified')
                self.assertEqual(out.selected, BASE)
                self.assertEqual(out.candidate_count, 2)
                self.assertIsNone(out.support)
                self.assertIsNone(out.residuals)
                self.assertIsNone(out.gap)

    def test_single_known_empty_matching_is_not_an_uncertified_output(self):
        inputs = graph((), ng=0, na=2, base=())
        out = self.decide(inputs, cover(inputs), ground_distances=None, aerial_distances=None)
        self.assertEqual(out.status, 'single_candidate')
        self.assertEqual(out.selected, ())
        self.assertEqual(out.candidate_count, 1)
        self.assertIsNone(out.support)
        self.assertIsNone(out.residuals)

    def test_capacity_and_node_cutoffs_do_not_rank_or_return_a_fallback(self):
        inputs = graph()
        for limits in (dict(capacity=1), dict(nodes=1)):
            with self.subTest(limits=limits):
                out = self.decide(inputs, cover(inputs, **limits))
                self.assertEqual(out.status, 'candidate_unverified')
                self.assertIsNone(out.selected)
                self.assertIsNone(out.candidate_count)
                self.assertIsNone(out.support)
                self.assertIsNone(out.residuals)
                self.assertIsNone(out.gap)

    def test_a_nonempty_but_incomplete_cover_is_rejected_before_comparison(self):
        inputs = graph()
        witness = cover(inputs)
        self.assertGreater(len(witness), 1)
        with self.assertRaises(ValueError):
            self.decide(inputs, witness[:-1])

    def test_zero_distance_is_readable_and_residual_terms_are_clipped(self):
        inputs = graph()
        witness = cover(inputs)
        # Two coincident ground points and two coincident aerial points.
        dg = {(0, 1): 3., (0, 2): 0., (1, 2): 3.}
        da = {(0, 1): 3., (0, 2): 3., (1, 2): 0.}
        out = self.decide(inputs, witness, ground_distances=dg, aerial_distances=da, scale_m=1.)
        self.assertEqual(out.support, ((0, 1), (0, 2), (1, 2)))
        self.assertEqual(dict(out.residuals), {BASE: 2. / 3., SWAP: 0.})
        self.assertEqual(out.selected, SWAP)

    def test_rounded_equal_display_residuals_do_not_hide_a_strict_termwise_gap(self):
        inputs = graph()
        dg = {(0, 1): 1.0625, (0, 2): 0., (1, 2): 1.0625}
        da = {(0, 1): .0625, (0, 2): .5, (1, 2): nextafter(.5, 0.)}
        out = self.decide(inputs, cover(inputs), ground_distances=dg, aerial_distances=da, scale_m=1.)
        self.assertEqual(dict(out.residuals), {BASE: .6875, SWAP: .6875})
        self.assertEqual(out.gap, (2. ** -54) / 3.)
        self.assertEqual(out.status, 'relation_selected')
        self.assertEqual(out.selected, SWAP)

    def test_positive_gap_that_underflows_cannot_be_reported_as_a_tie(self):
        inputs = graph(((0, 0), (1, 1), (2, 2), (2, 3)), na=4)
        dg = {(0, 1): 1., (0, 2): 0., (1, 2): 1.}
        da = {(0, 1): 1., (0, 2): nextafter(0., 1.), (1, 2): 1., (0, 3): 0., (1, 3): 1.}
        with self.assertRaises(ArithmeticError):
            self.decide(inputs, cover(inputs), ground_distances=dg, aerial_distances=da, scale_m=1.)

    def test_invalid_geometry_flag_distances_or_parameters_are_rejected(self):
        inputs = graph()
        witness = cover(inputs)
        for options in ({'geometry_qualified': 1}, {'scale_m': 0.}, {'margin': -1.}, {'q_min': 0},
                        {'ground_distances': {(1, 0): 3.}}, {'ground_distances': {(0, 3): 3.}},
                        {'aerial_distances': {(0, 1): -1.}}, {'aerial_distances': {(0, 1): float('nan')}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.decide(inputs, witness, **options)


if __name__ == '__main__':
    unittest.main(verbosity=2)
