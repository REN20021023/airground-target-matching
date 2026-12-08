"""Synthetic checks of the R-E baseline against the original joint cost."""
from itertools import combinations, product
import unittest

from experiments_real.ch3_relation.solve_current_graph import solve_baseline


class CurrentBaselineTest(unittest.TestCase):
    def solve(self, edges, ng=2, na=2, *, reject_g=1., reject_a=2.):
        return solve_baseline(n_ground=ng, n_aerial=na, legal_edges=edges,
                              reject_ground_m=reject_g, reject_aerial_m=reject_a)

    def test_both_reject_costs_apply_without_filtering_the_input_graph(self):
        edges = [[0, 1, 2.5], [1, 0, 3.], [1, 2, 3.5]]
        out = self.solve(edges, na=3)
        # 2.5 exceeds each separate cost, but linking saves 0.5 over two rejections.
        self.assertEqual(out.pairs, ((0, 1),))
        self.assertEqual(out.benefit_m, .5)
        self.assertEqual(edges, [[0, 1, 2.5], [1, 0, 3.], [1, 2, 3.5]])

    def test_equal_benefit_prefers_one_edge_even_when_its_index_is_later(self):
        # The off-diagonal pair has 1+1; the singleton has 2.
        out = self.solve([(0, 1, 2.), (1, 0, 2.), (1, 1, 1.)])
        self.assertEqual(out.pairs, ((1, 1),))
        self.assertEqual(out.benefit_m, 2.)

    def test_equal_count_and_benefit_use_indices_not_solver_or_input_order(self):
        edges = [(0, 0, 2.), (0, 1, 1.), (1, 0, 2.), (1, 1, 1.)]
        for data in (edges, edges[::-1]):
            with self.subTest(edges=data):
                out = self.solve(data)
                self.assertEqual(out.pairs, ((0, 0), (1, 1)))
                self.assertEqual(out.benefit_m, 3.)

    def test_early_edge_cannot_displace_a_better_joint_completion(self):
        edges = [(i, j, 1.) for i, j in ((0, 0), (0, 1), (0, 2), (1, 0), (2, 1), (2, 2))]
        out = self.solve(edges, ng=3, na=3)
        self.assertEqual(out.pairs, ((0, 1), (1, 0), (2, 2)))
        self.assertEqual(out.benefit_m, 6.)

    def test_small_strict_gain_is_not_a_cardinality_tie(self):
        out = self.solve([(0, 1, 2. - 3e-10), (1, 0, 2.), (1, 1, 1.)])
        self.assertEqual(out.pairs, ((0, 1), (1, 0)))
        self.assertGreater(out.benefit_m, 2.)

    def test_empty_graph_or_only_nonpositive_savings_chooses_empty(self):
        for ng, na, edges in [(0, 0, []), (0, 3, []), (3, 0, []),
                              (2, 2, []), (1, 2, [(0, 0, 3.), (0, 1, 3.1)])]:
            with self.subTest(ng=ng, na=na, edges=edges):
                out = self.solve(edges, ng, na)
                self.assertEqual(out.pairs, ())
                self.assertEqual(out.benefit_m, 0.)

    def test_more_than_four_endpoints_are_not_cropped(self):
        edges = [(i, i+1, 0.) for i in range(5)] + [(0, 0, 3.)]
        out = self.solve(edges, ng=5, na=6)
        self.assertEqual(out.pairs, ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)))
        self.assertEqual(out.benefit_m, 15.)

    def test_bad_cost_or_edge_cannot_be_silently_filtered(self):
        for edges in ([(0, 0, 1.), (0, 0, 2.)], [(0, 2, 1.)], [(False, 0, 1.)],
                      [(0, 0, float('nan'))], [(0, 0, -1.)]):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                self.solve(edges)
        with self.assertRaises(ValueError):
            self.solve([], reject_g=float('inf'))
        with self.assertRaises(ValueError):
            self.solve([], ng=-1)

    def test_all_small_rectangular_grids_match_direct_joint_cost(self):
        # The oracle enumerates legal matchings and pays both unmatched costs
        # directly; it does not reuse the solver's benefit or dummy construction.
        for ng, na in ((2, 3), (3, 2)):
            keys = tuple(product(range(ng), range(na)))
            for values in product((None, 1., 2.), repeat=len(keys)):
                costs = {p: c for p, c in zip(keys, values) if c is not None}
                expected = (ng + 2 * na, 0, ())
                for k in range(1, min(ng, na) + 1):
                    for pairs in combinations(costs, k):
                        if len({i for i, _ in pairs}) != k or len({j for _, j in pairs}) != k:
                            continue
                        total = sum(costs[p] for p in pairs) + (ng - k) + 2 * (na - k)
                        expected = min(expected, (total, k, pairs))
                out = self.solve([(i, j, c) for (i, j), c in costs.items()], ng, na)
                self.assertEqual(out.pairs, expected[2], (ng, na, costs))
                self.assertEqual(out.benefit_m, ng + 2 * na - expected[0], (ng, na, costs))


if __name__ == '__main__':
    unittest.main(verbosity=2)
