"""Synthetic boxes only: no scene runner, stored predictions or dataset reads."""
from hashlib import sha256
from itertools import product
import json
from math import nextafter, pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments_real.ch3_relation.annotation_inventory import (
    AnnotationLimits, AnnotationRow, CoverageClaim, FrameInventory, read_annotation_inventory,
)
from experiments_real.ch3_relation.side_link import BevBox, link_side


def complete(*tokens):
    rows = tuple(AnnotationRow(token, f'instance-{token}', 'category_car',
                               (0., 0., 0.), (3., 2., 1.), (1., 0., 0., 0.), i, '0' * 64)
                 for i, token in enumerate(tokens))
    return FrameInventory('synthetic-sample', len(rows), rows, 'independent/frame-coverage')


def box(x=0., y=0., sx=3., sy=2., yaw=0., label='car'):
    return BevBox(label, x, y, sx, sy, yaw)


def link(predicted, annotated, *, endpoint_ids=None, frame=None, threshold=.3):
    if endpoint_ids is None:
        endpoint_ids = tuple(predicted)
    if frame is None:
        frame = complete(*annotated)
    return link_side(endpoint_ids=endpoint_ids, prediction_boxes=predicted, frame=frame,
                     annotation_boxes=annotated, min_iou=threshold)


def tokens(links):
    return tuple((row.endpoint_id, row.annotation_token) for row in links)


class SideLinkTest(unittest.TestCase):
    def test_gate_before_assignment_preserves_two_lower_iou_links(self):
        # IoU [[1, 1/3], [1/3, 0]]: maximizing total alone then filtering keeps only one.
        links = link({'p0': box(), 'p1': box(-1.5)}, {'a': box(), 'b': box(1.5)})
        self.assertEqual(tokens(links), (('p0', 'b'), ('p1', 'a')))
        self.assertAlmostEqual(links[0].iou, 1/3)
        self.assertEqual(links[0].instance_token, 'instance-b')

    def test_secondary_iou_overrides_earliest_annotation(self):
        links = link({'p0': box(), 'p1': box(1.)}, {'a': box(1.), 'z': box()})
        self.assertEqual(tokens(links), (('p0', 'z'), ('p1', 'a')))
        self.assertEqual(tuple(row.iou for row in links), (1., 1.))

    def test_small_positive_iou_improvement_is_not_a_tie(self):
        links = link({'p0': box()}, {'a': box(1e-10), 'z': box()})
        self.assertEqual(tokens(links), (('p0', 'z'),))

    def test_ties_use_frozen_prediction_order_then_annotation_token(self):
        predicted = {pid: box() for pid in ('p-last', 'p-a', 'p-z')}
        annotated = {'z': box(), 'a': box()}
        for frame in (complete('z', 'a'), complete('a', 'z')):
            with self.subTest(inventory=tuple(row.token for row in frame.annotations)):
                links = link(predicted, annotated, endpoint_ids=('p-z', 'p-a', 'p-last'), frame=frame)
                self.assertEqual(tokens(links), (('p-z', 'a'), ('p-a', 'z'), ('p-last', None)))
                self.assertIsNone(links[-1].instance_token)
                self.assertIsNone(links[-1].iou)

    def test_gate_includes_exact_boundary_without_widening_it(self):
        # Equal 3x2 rectangles displaced one metre along x have IoU exactly 1/2.
        predicted, annotated = {'p': box()}, {'a': box(1.)}
        self.assertEqual(link(predicted, annotated, threshold=.5)[0].iou, .5)
        self.assertIsNone(link(predicted, annotated, threshold=nextafter(.5, 1.))[0].annotation_token)

    def test_rotation_uses_intersection_not_axis_aligned_envelopes(self):
        # Co-centred side-2 square and its 45-degree rotation: IoU is 1/sqrt(2).
        links = link({'p': box(sx=2.)}, {'a': box(sx=2., yaw=pi/4)}, threshold=.65)
        self.assertEqual(tokens(links), (('p', 'a'),))
        self.assertAlmostEqual(links[0].iou, sqrt(.5), places=13)

    def test_yaw_is_ccw_about_the_centre_and_size_x_is_the_local_x_axis(self):
        # Shift one metre along the +45 degree long axis of two equal 4x1 boxes.
        d = sqrt(.5)
        links = link({'p': box(10., -20., 4., 1., pi/4)}, {'a': box(10.+d, -20.+d, 4., 1., pi/4)})
        self.assertEqual(tokens(links), (('p', 'a'),))
        self.assertAlmostEqual(links[0].iou, 3/5, places=13)

    def test_local_only_annotations_are_eligible_but_other_classes_are_not(self):
        predicted = {'p': box(), 'wrong-class': box(8., label='pedestrian')}
        annotated = {'local-only': box(), 'other-class': box(8.)}
        links = link(predicted, annotated)
        self.assertEqual(tokens(links), (('p', 'local-only'), ('wrong-class', None)))

    def test_certified_empty_and_missing_coverage_are_distinct(self):
        predicted = {'p': box()}
        self.assertEqual(tokens(link(predicted, {}, frame=complete())), (('p', None),))
        for count in (0, 2):
            absent = FrameInventory('synthetic-sample', count, None, None)
            self.assertIsNone(link(predicted, None, frame=absent))
            with self.assertRaises(ValueError):
                link(predicted, {}, frame=absent)

    def test_projection_cannot_silently_drop_or_add_endpoints_or_annotations(self):
        for annotated in ({'a': box()}, {'a': box(), 'b': box(), 'other': box()}):
            with self.subTest(annotated=tuple(annotated)), self.assertRaises(ValueError):
                link({'p': box()}, annotated, frame=complete('a', 'b'))
        for endpoints in (('p', 'missing'), (), ('p', 'p')):
            with self.subTest(endpoints=endpoints), self.assertRaises(ValueError):
                link({'p': box()}, {}, endpoint_ids=endpoints)

    def test_invalid_box_dimensions_numbers_and_threshold_are_not_no_links(self):
        for params in ({'x': True}, {'y': float('nan')}, {'sx': 0.}, {'sy': -1.}, {'yaw': float('inf')}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                link({'p': box(**params)}, {'a': box()})
        for threshold in (0., -1., True, 1.1, float('nan')):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                link({'p': box()}, {'a': box()}, threshold=threshold)

    def test_reader_frame_retains_annotation_and_instance_keys(self):
        raw = json.dumps([dict(token='local-token', instance_token='identity-from-table',
                               sample_token='synthetic-sample', category_token='category_car',
                               translation=[0, 0, 0], size=[3, 2, 1], rotation=[1, 0, 0, 0])]).encode()
        pin = sha256(raw).hexdigest()
        claim = CoverageClaim('plan', 'synthetic-sample', 'aerial', pin, 1, 'independent/ref')
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'synthetic.json'
            path.write_bytes(raw)
            inv = read_annotation_inventory(path=path, plan_ref='plan', side='aerial',
                                            frame_refs=('synthetic-sample',), source_sha256=pin,
                                            coverage={'synthetic-sample': claim},
                                            limits=AnnotationLimits(len(raw), 1024, 1, 1))
        pred, = link({'p': box()}, {'local-token': box()}, frame=inv.frames[0], threshold=1.)
        self.assertEqual((pred.endpoint_id, pred.annotation_token, pred.instance_token, pred.iou),
                         ('p', 'local-token', 'identity-from-table', 1.))

    def test_small_rectangular_cases_against_direct_matching_enumeration(self):
        # The only positive overlaps in this grid are exactly 1 or 1/2.
        placements = [xy for n in range(3) for xy in product((0., 1., 4.), repeat=n)]
        for xs, ys in product(placements, repeat=2):
            predicted = {str(i): box(x) for i, x in enumerate(xs)}
            annotated = {str(j): box(y) for j, y in enumerate(ys)}
            candidates = []
            for js in product(range(-1, len(ys)), repeat=len(xs)):
                pairs = tuple((i, j) for i, j in enumerate(js) if j >= 0)
                if (len({j for _, j in pairs}) < len(pairs)
                        or any(abs(xs[i] - ys[j]) > 1. for i, j in pairs)):
                    continue
                area_score = sum(2 if xs[i] == ys[j] else 1 for i, j in pairs)
                candidates.append((-len(pairs), -area_score, pairs))
            expected = min(candidates)[2]
            actual = tuple((int(row.endpoint_id), int(row.annotation_token))
                           for row in link(predicted, annotated) if row.annotation_token is not None)
            with self.subTest(xs=xs, ys=ys):
                self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
