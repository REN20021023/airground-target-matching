"""Evaluation-only annotation intake on files made inside a temporary directory."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments_real.ch3_relation.annotation_inventory import (
    AnnotationLimits, CoverageClaim, read_annotation_inventory,
)


PLAN = 'synthetic-reference-plan'
A, B, C = 'sample_A', 'sample_B', 'sample_C'


def annotation(sample, actor, **changes):
    return dict(token=f'annotation_{sample}_{actor}', sample_token=sample,
                instance_token=f'instance_{actor}', id=actor, category_token='category_car',
                translation=[1.25, -2., 3.], size=[1.5, 3., 1.25], rotation=[1., 0., 0., 0.],
                visibility_token='visibility_1', attribute_tokens=['attribute_default'],
                prev='', next='', num_lidar_pts=1, num_radar_pts=1, vis_side='vehicle') | changes


def encode(rows):
    return (' \n' + json.dumps(rows, ensure_ascii=False, separators=(',', ':')) + '\t\r\n').encode()


class AnnotationInventoryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'synthetic_annotations.json'

    def write(self, raw):
        self.path.write_bytes(raw)
        return sha256(raw).hexdigest()

    def arrive(self, raw):
        self.pin = self.write(raw)
        self.limits = AnnotationLimits(max_bytes=len(raw), max_record_bytes=1024,
                                       max_records=12, max_retained=8, chunk_bytes=5)

    def claim(self, frame, count):
        return CoverageClaim(PLAN, frame, 'ground', self.pin, count, f'independent/{frame}')

    def read_inventory(self, **changes):
        return read_annotation_inventory(**(dict(path=self.path, plan_ref=PLAN, side='ground',
                                                frame_refs=(A,), source_sha256=self.pin,
                                                coverage={}, limits=self.limits) | changes))

    def test_projects_all_planned_rows_in_plan_order_without_linking_objects(self):
        self.arrive(encode([annotation('off_plan', 8), annotation(A, 7), annotation(B, 7),
                            annotation(A, 9, attribute_tokens=['备注 \\" { ]'])]))
        inv = self.read_inventory(frame_refs=(B, A), coverage={A: self.claim(A, 2), B: self.claim(B, 1)})
        self.assertEqual((inv.plan_ref, inv.side, inv.source_sha256), (PLAN, 'ground', self.pin))
        self.assertEqual(inv.rows_read, 4)
        self.assertEqual(inv.bytes_read, self.path.stat().st_size)
        b, a = inv.frames
        self.assertEqual((b.frame_ref, a.frame_ref), (B, A))
        self.assertEqual((a.observed_count, b.observed_count), (2, 1))
        self.assertEqual([row.instance_token for row in a.annotations], ['instance_7', 'instance_9'])
        self.assertEqual([row.record_index for row in a.annotations], [1, 3])
        self.assertEqual(b.annotations[0].instance_token, 'instance_7')  # valid in a different sample
        car = a.annotations[0]
        self.assertEqual((car.token, car.category_token), ('annotation_sample_A_7', 'category_car'))
        self.assertEqual((car.translation, car.size, car.rotation),
                         ((1.25, -2., 3.), (1.5, 3., 1.25), (1., 0., 0., 0.)))
        self.assertEqual(car.record_sha256, sha256(json.dumps(annotation(A, 7), ensure_ascii=False,
                                                              separators=(',', ':')).encode()).hexdigest())

    def test_does_not_treat_absence_or_observed_rows_as_proof_of_coverage(self):
        self.arrive(encode([annotation(C, 3)]))
        inv = self.read_inventory(frame_refs=(A, B, C), coverage={A: self.claim(A, 0)})
        empty, absent, partial = inv.frames
        self.assertEqual((empty.annotations, empty.coverage_ref), ((), 'independent/sample_A'))
        self.assertIsNone(absent.annotations)
        self.assertIsNone(partial.annotations)
        self.assertEqual((empty.observed_count, absent.observed_count, partial.observed_count), (0, 0, 1))
        self.assertIsNone(partial.coverage_ref)

    def test_accepts_a_whole_empty_table_with_frame_coverage(self):
        self.arrive(encode([]))
        inv = self.read_inventory(coverage={A: self.claim(A, 0)})
        self.assertEqual(inv.rows_read, 0)
        self.assertEqual(inv.frames[0].annotations, ())

    def test_reads_and_pins_the_suffix_even_after_all_requested_rows_were_found(self):
        raw = encode([annotation(A, 7), annotation('off_plan', 8)])
        self.arrive(raw)
        changed = raw.replace(b'annotation_off_plan_8', b'annotation_off_plan_6')
        self.assertNotEqual(raw, changed)
        self.assertEqual(len(raw), len(changed))
        self.path.write_bytes(changed)
        with self.assertRaises(ValueError):
            self.read_inventory(coverage={A: self.claim(A, 1)})

    def test_rejects_incomplete_or_trailing_json_even_under_the_matching_pin(self):
        whole = encode([annotation(A, 7)]).rstrip()
        for raw in (whole[:-1], whole + b' extra', whole[:-1] + b',]'):
            with self.subTest(tail=raw[-8:]):
                self.arrive(raw)
                with self.assertRaises(ValueError):
                    self.read_inventory(coverage={A: self.claim(A, 1)})

    def test_cannot_reuse_coverage_from_another_plan_frame_side_or_table(self):
        self.arrive(encode([annotation(A, 7)]))
        claim = self.claim(A, 1)
        for bad in (replace(claim, plan_ref='another-plan'), replace(claim, frame_ref=B),
                    replace(claim, side='aerial'), replace(claim, source_sha256='0' * 64)):
            with self.subTest(claim=bad), self.assertRaises(ValueError):
                self.read_inventory(coverage={A: bad})
        with self.assertRaises(ValueError):
            self.read_inventory(coverage={B: self.claim(B, 0)})

    def test_coverage_count_conflicts_are_not_returned_as_complete(self):
        self.arrive(encode([annotation(A, 7)]))
        for claim in (self.claim(A, 0), self.claim(A, 2)):
            with self.subTest(count=claim.annotation_count), self.assertRaises(ValueError):
                self.read_inventory(coverage={A: claim})

    def test_rejects_duplicate_planned_instances_or_annotation_tokens(self):
        for second in (annotation(A, 7, token='another_annotation_of_the_same_instance'),
                       annotation(B, 7, token='annotation_sample_A_7')):
            with self.subTest(second=second['token']):
                self.arrive(encode([annotation(A, 7), second]))
                with self.assertRaises(ValueError):
                    self.read_inventory(frame_refs=(A, B))

    def test_rejects_bad_box_fields_in_planned_records(self):
        for changes in (dict(translation=[True, 0., 0.]), dict(size=[1., 0., 1.]),
                        dict(rotation=[0., 0., 0., 0.]), dict(rotation=[1., 0., 0.]),
                        dict(category_token='')):
            with self.subTest(changes=changes):
                self.arrive(encode([annotation(A, 7, **changes)]))
                with self.assertRaises(ValueError):
                    self.read_inventory(coverage={A: self.claim(A, 1)})

    def test_cannot_classify_a_row_without_a_valid_sample_key_as_off_plan(self):
        row = annotation('off_plan', 8)
        del row['sample_token']
        self.arrive(encode([annotation(A, 7), row]))
        with self.assertRaises(ValueError):
            self.read_inventory(coverage={A: self.claim(A, 1)})

    def test_does_not_crop_to_a_byte_record_or_retention_budget(self):
        raw = encode([annotation(A, 7), annotation(A, 9), annotation('off_plan', 8)])
        self.arrive(raw)
        for changes in (dict(max_bytes=len(raw) - 1), dict(max_record_bytes=32),
                        dict(max_records=2, max_retained=2), dict(max_retained=1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.read_inventory(coverage={A: self.claim(A, 2)}, limits=replace(self.limits, **changes))

    def test_duplicate_plan_frames_cannot_alias_a_coverage_record(self):
        self.arrive(encode([]))
        with self.assertRaises(ValueError):
            self.read_inventory(frame_refs=(A, A), coverage={A: self.claim(A, 0)})


if __name__ == '__main__':
    unittest.main(verbosity=2)
