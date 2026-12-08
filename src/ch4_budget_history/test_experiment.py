"""Small behavioral tests; the real Griffin results are produced by the CLI."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

p = Path(__file__).with_name('run_experiment.py')
if p.is_file():
    spec = importlib.util.spec_from_file_location('ch4_experiment', p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
else:
    m = None


def implementation():
    if m is None:
        raise AssertionError('Chapter 4 experiment implementation is missing')
    return m


class ExperimentTests(unittest.TestCase):
    def test_assignment_rejects_on_both_sides_before_not_after_optimization(self):
        c = implementation()
        cost = np.array([[1.0, 3.0], [3.0, 8.0]])
        legal = np.ones((2, 2), dtype=bool)
        self.assertEqual(c.partial_assignment(cost, legal, 2., 2.), {(0, 0)})
        legal[0, 0] = False
        self.assertEqual(c.partial_assignment(cost, legal, 2., 2.), {(0, 1), (1, 0)})
        self.assertEqual(c.partial_assignment(np.empty((2, 0)), legal[:, :0], 2., 2.), set())

    def test_budget_has_its_own_closed_loop_and_history_alone_does_not_refresh(self):
        c = implementation()
        cfg = c.Config(eta=0.25)
        fixed = c.HistoryArm('fixed_hist', cfg)
        budget = c.HistoryArm('budget_hist', cfg)
        keys = (('g',), ('a', 'b'))
        legal = np.ones((1, 2), dtype=bool)
        first, second = np.array([[2.0, 4.5]]), np.array([[3.75, 3.25]])
        for arm in (fixed, budget):
            start = arm.step(0, first, legal, {(0, 0)}, *keys)
            self.assertEqual(start.pairs, {(0, 0)})
            self.assertEqual(start.reads, {})
            self.assertEqual(start.refreshes, {(0, 0)})
        f = fixed.step(100_000, second, legal, {(0, 1)}, *keys)
        b = budget.step(100_000, second, legal, {(0, 1)}, *keys)
        self.assertEqual(f.pairs, {(0, 0)})
        self.assertEqual(f.refreshes, set())
        self.assertEqual(b.pairs, {(0, 1)})
        self.assertEqual(b.refreshes, {(0, 1)})
        self.assertAlmostEqual(b.weight * b.available, 0.25)
        self.assertAlmostEqual(f.loss, .5)
        self.assertAlmostEqual(b.loss, 0.)
        self.assertEqual(set(fixed.step(200_000, second, legal, {(0, 1)}, *keys).reads), {(0, 0)})
        bb = budget.step(200_000, second, legal, {(0, 1)}, *keys)
        self.assertEqual(set(bb.reads), {(0, 1)})
        self.assertEqual(bb.available, 0.0)
        self.assertEqual(bb.weight, cfg.lambda_max)

    def test_conflict_pauses_without_deleting_and_ttl_is_inclusive(self):
        c = implementation()
        cfg = c.Config(tau=1., tmax=1., delta=0.5)
        arm = c.HistoryArm('fixed_hist', cfg)
        self.assertEqual(arm.step(0, np.array([[3.]]), np.ones((1, 1), bool), {(0, 0)}, ('g',), ('a',)).refreshes, {(0, 0)})
        step = lambda t, cost: arm.step(t, np.array([[cost]]), np.ones((1, 1), bool), set(), ('g',), ('a',))
        self.assertEqual(step(100_000, 4.51).reads, {})
        read = step(1_000_000, 4.5).reads[(0, 0)]
        self.assertAlmostEqual(read.support, 0.36787944117144233)
        self.assertEqual(read.written_us, 0)
        self.assertEqual(step(1_000_001, 4.5).reads, {})

    def test_invalid_oracle_key_blocks_refresh_not_current_match(self):
        c = implementation()
        arm = c.HistoryArm('budget_hist', c.Config())
        f = arm.step(0, np.array([[1.]]), np.ones((1, 1), bool), {(0, 0)}, ('g',), (None,))
        self.assertEqual(f.pairs, {(0, 0)})
        self.assertEqual(f.refreshes, set())

    def test_tracker_compensates_ego_motion_and_never_recycles_expired_key(self):
        c = implementation()
        tracker = c.Tracker('scene/ground', c.Config())
        def obs(local_x, ego_x):
            return c.Detections(('car',), ('det',), np.array([[local_x, 0., -1., 2., 4., 2., 0.]]), np.eye(3), np.array([ego_x, 0., 0.]))
        first, = tracker.update(obs(20., 0.), 0)
        second, = tracker.update(obs(8., 12.), 100_000)
        third, = tracker.update(obs(7., 13.), 900_000)
        self.assertEqual(first, second)
        self.assertNotEqual(second, third)

    def test_constant_velocity_disambiguates_two_same_class_detections(self):
        c = implementation()
        tracker = c.Tracker('scene/ground', c.Config(track_base_m=4.))
        def obs(xs):
            boxes = np.array([[x, 0., 0., .2, .2, 1., 0.] for x in xs])
            return c.Detections(('car', 'car'), ('first', 'second'), boxes, np.eye(3), np.zeros(3))
        a, b = tracker.update(obs([0., 7.]), 0)
        self.assertEqual(tracker.update(obs([2., 5.]), 100_000), (a, b))
        self.assertEqual(tracker.update(obs([3., 4.]), 200_000), (b, a))

    def test_rotated_local_bev_and_height_follow_legacy_lidar_convention(self):
        c = implementation()
        box = np.array([[1., 3., -4., 2., 4., 2., np.pi/4]])
        d = c.Detections(('car',), ('det',), box, np.eye(3), np.zeros(3))
        np.testing.assert_allclose(d.centers[0], [1., 3., -3.])
        # Local +y, the long dimension, rotates clockwise towards +x.
        self.assertAlmostEqual(c.bev_iou(d.local_polys[0], c.rectangles(box)[0]), 1.)
        self.assertGreater(c.bev_iou(d.local_polys[0], c.rectangles(np.array([[2., 4., 0., 2., 4., 2., np.pi/4]]))[0]), .4)
        self.assertLess(c.bev_iou(d.local_polys[0], c.rectangles(np.array([[0., 4., 0., 2., 4., 2., np.pi/4]]))[0]), .3)

    def test_eval_counts_unlinked_selected_edges_and_true_ids_outside_graph(self):
        c = implementation()
        g, a = ('x', None), ('x', 'y')
        truth = {'x', 'y', 'z'}
        true_edges = c.evaluation_edges(g, a, truth)
        self.assertEqual(c.edge_counts({(0, 0), (1, 1)}, true_edges, len(truth)), (1, 1, 2))
        self.assertEqual(c.edge_counts(set(), true_edges, len(truth)), (0, 0, 3))
        self.assertEqual(c.edge_changes({(0, 1)}, {(0, 0)}, true_edges), (1, 1, 0, 0))

    def test_adjacency_has_undefined_cases_and_detects_order_change(self):
        c = implementation()
        a = {str(i): (x, 0., 0.) for i, x in enumerate([0., 1., 4., 9.])}
        b = {**a, '2': (15., 0., 0.)}
        self.assertEqual(c.adjacency_change(a, a), (0., None, 4))
        self.assertAlmostEqual(c.adjacency_change(a, b)[0], 6 / 11)
        self.assertIsNone(c.adjacency_change(a, {'0': (0., 0., 0.)})[0])
        tie = {str(i): (x, 0., 0.) for i, x in enumerate([0., 1., -2., 2.])}
        self.assertIsNone(c.adjacency_change(tie, a)[0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
