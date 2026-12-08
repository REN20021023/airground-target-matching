"""Synthetic coverage and boundary checks on the full frozen current graph."""
from itertools import combinations, product
from math import nextafter
import unittest

from experiments_real.ch3_relation.solve_current_graph import solve_baseline

from experiments_real.ch3_relation.search_near_optimal import (
    search_near_optimal, verify_near_optimal_cover,
)


def graph(edges=(), *, ng=1, na=1, base=(), epsilon=0.):
    return dict(n_ground=ng, n_aerial=na, legal_edges=edges,
                reject_ground_m=1., reject_aerial_m=2.,
                baseline_pairs=base, epsilon_m=epsilon)


class NearOptimalTest(unittest.TestCase):
    def search(self, inputs, *, capacity=16, nodes=128):
        return search_near_optimal(**inputs, max_candidates=capacity, max_nodes=nodes)

    def verify(self, inputs, cover):
        return verify_near_optimal_cover(**inputs, cover=cover)

    def assert_incomplete(self, result, status, observed=None):
        self.assertEqual(result.status, status)
        self.assertIsNone(result.candidate_count)
        self.assertEqual(result.candidates, ())
        self.assertEqual(result.cover, ())
        if observed is not None:
            self.assertEqual(result.observed_at_anchor, observed)

    def test_unmatched_zero_and_negative_edges_survive_inclusive_threshold(self):
        # Savings 1, 0, -1 and -1.25. The third linked choice's bound at
        # depth one is exactly the threshold; the fourth is strictly below it.
        inputs = graph([(0, 3, 4.25), (0, 0, 2.), (0, 1, 3.), (0, 2, 4.)],
                       ng=2, na=4, base=((0, 0),), epsilon=2.)
        result = self.search(inputs)
        self.assertEqual(result.status, 'complete')
        self.assertEqual(result.candidates, ((), ((0, 0),), ((0, 1),), ((0, 2),)))
        self.assertEqual(self.verify(inputs, result.cover), result.candidates)

    def test_exactly_k_and_exactly_the_node_budget_can_still_finish(self):
        result = self.search(graph([(0, 0, 3.)]), capacity=2, nodes=3)
        self.assertEqual(result.status, 'complete')
        self.assertEqual(result.candidate_count, 2)
        self.assertEqual(result.nodes_visited, 3)
        self.assertEqual(result.candidates, ((), ((0, 0),)))

    def test_k_plus_one_discards_the_visible_prefix_and_exact_count(self):
        result = self.search(graph([(0, 0, 3.), (0, 1, 3.)], na=2), capacity=2)
        self.assert_incomplete(result, 'capacity_exceeded', observed=3)

    def test_node_limit_leaves_count_unknown_even_after_k_observations(self):
        result = self.search(graph([(0, 0, 3.), (0, 1, 3.)], na=2), capacity=2, nodes=3)
        self.assert_incomplete(result, 'node_limit', observed=2)
        self.assertEqual(result.nodes_visited, 3)

    def test_capacity_count_at_an_unverified_anchor_is_not_a_near_optimal_count(self):
        # The no-edge anchor and first zero edge reach capacity before the +1
        # edge can disprove this anchor. The true epsilon=0 set has only one item.
        result = self.search(graph([(0, 0, 3.), (0, 1, 2.)], na=2), capacity=1)
        self.assert_incomplete(result, 'capacity_exceeded', observed=2)

    def test_seen_better_leaf_disqualifies_the_supplied_baseline(self):
        inputs = graph([(0, 0, 2.)])
        self.assert_incomplete(self.search(inputs), 'baseline_suboptimal')
        with self.assertRaises(ValueError):
            self.verify(inputs, ((None,), (0,)))

    def test_both_cardinality_and_index_ties_can_disqualify_the_baseline(self):
        inputs = graph([(0, 0, 3.)], base=((0, 0),))
        self.assert_incomplete(self.search(inputs), 'baseline_tie_mismatch')
        with self.assertRaises(ValueError):
            self.verify(inputs, ((None,), (0,)))
        inputs = graph([(0, 1, 2.), (0, 0, 2.)], na=2, base=((0, 1),))
        self.assert_incomplete(self.search(inputs), 'baseline_tie_mismatch')

    def test_signed_comparison_does_not_round_a_strict_loss_to_a_tie(self):
        big = float(2**52)
        base = ((0, 0), (1, 1))
        inputs = graph([(0, 0, 0.), (1, 1, big - .5)], ng=2, na=2, base=base)
        inputs.update(reject_ground_m=big, reject_aerial_m=0.)
        # These two rounded benefit totals are equal, but the loss is 0.5.
        below = self.search(dict(inputs, epsilon_m=nextafter(.5, 0.)))
        exact = self.search(dict(inputs, epsilon_m=.5))
        self.assertEqual(below.candidates, (base,))
        self.assertEqual(exact.candidates, (((0, 0),), base))

    def test_replay_recovers_candidates_from_a_strictly_pruned_cover(self):
        inputs = graph([(0, 0, 1.)], ng=2, base=((0, 0),))
        self.assertEqual(self.verify(inputs, ((None,), (0, None))), (((0, 0),),))

    def test_replay_rejects_a_prune_at_equality(self):
        inputs = graph([(0, 0, 3.)], ng=2)
        with self.assertRaises(ValueError):
            self.verify(inputs, ((None, None), (0,)))

    def test_replay_rejects_a_missing_unmatched_branch(self):
        with self.assertRaises(ValueError):
            self.verify(graph([(0, 0, 3.)]), ((0,),))

    def test_replay_rejects_overlapping_or_duplicate_prefixes(self):
        for cover in (((), (None,)), ((None,), ()), ((None,), (None,))):
            with self.subTest(cover=cover), self.assertRaises(ValueError):
                self.verify(graph(), cover)

    def test_replay_rejects_a_branch_that_uses_the_same_column_twice(self):
        inputs = graph([(0, 0, 3.), (1, 0, 3.)], ng=2)
        with self.assertRaises(ValueError):
            self.verify(inputs, ((None, None), (None, 0), (0, None), (0, 0)))

    def test_empty_sides_have_one_candidate_not_an_unknown_count(self):
        for ng, na in ((0, 0), (0, 3), (3, 0)):
            with self.subTest(ng=ng, na=na):
                result = self.search(graph(ng=ng, na=na), capacity=1)
                self.assertEqual(result.status, 'complete')
                self.assertEqual(result.candidates, ((),))
                self.assertEqual(result.candidate_count, 1)

    def test_invalid_input_fails_instead_of_becoming_an_empty_graph(self):
        invalid = (graph([(0, 0, 1.), (0, 0, 2.)]), graph([(0, 1, 1.)]),
                   graph([(0, 0, float('nan'))]), graph(base=((0, 0),)),
                   graph(epsilon=-1.), graph(epsilon=float('inf')))
        for inputs in invalid:
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                self.search(inputs)
        for limits in ({'capacity': 0}, {'nodes': False}):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                self.search(graph(), **limits)

    def test_sum_overflow_cannot_produce_a_complete_result(self):
        inputs = graph([(0, 0, 0.), (1, 1, 0.)], ng=2, na=2)
        inputs.update(reject_ground_m=1e308, reject_aerial_m=0.)
        with self.assertRaises(ArithmeticError):
            self.search(inputs)

    def test_accepts_the_179_solver_pairs_without_cropping_the_frozen_graph(self):
        edges = [[i, i + 1, 0.] for i in range(5)] + [[0, 0, 3.]]
        inputs = graph(edges, ng=5, na=6)
        baseline = solve_baseline(**{k: v for k, v in inputs.items()
                                     if k not in ('baseline_pairs', 'epsilon_m')})
        result = self.search(dict(inputs, baseline_pairs=baseline.pairs), capacity=1)
        self.assertEqual(result.status, 'complete')
        self.assertEqual(result.candidates, (tuple((i, i + 1) for i in range(5)),))
        self.assertEqual(edges, [[i, i + 1, 0.] for i in range(5)] + [[0, 0, 3.]])

    def test_all_small_signed_grids_match_direct_joint_cost(self):
        keys = tuple(product(range(2), repeat=2))
        for values in product((None, 2., 3., 4.), repeat=len(keys)):
            costs = {key: c for key, c in zip(keys, values) if c is not None}
            # Independently enumerate subsets and pay both rejection costs;
            # neither the production DFS nor its benefit arithmetic is reused.
            pay = {(): 6.}
            for k in (1, 2):
                for pairs in combinations(costs, k):
                    if len({i for i, _ in pairs}) == len({j for _, j in pairs}) == k:
                        pay[pairs] = sum(costs[p] for p in pairs) + (2 - k) + 2 * (2 - k)
            baseline = min(pay, key=lambda p: (pay[p], len(p), p))
            for epsilon in (0., 1.):
                expected = tuple(sorted(p for p in pay if pay[p] - pay[baseline] <= epsilon))
                inputs = graph([(i, j, c) for (i, j), c in costs.items()],
                               ng=2, na=2, base=baseline, epsilon=epsilon)
                got = self.search(inputs)
                self.assertEqual(got.status, 'complete', inputs)
                self.assertEqual(got.candidates, expected, inputs)


if __name__ == '__main__':
    unittest.main(verbosity=2)
