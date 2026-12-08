"""Synthetic tests for the explicitly selected Griffin annotation layout."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments_real.ch3_relation.annotation_inventory import (
    AnnotationLimits, CoverageClaim, read_annotation_inventory,
)
from experiments_real.ch3_relation.test_annotation_inventory import annotation


PLAN = 'synthetic-pretty-annotation-plan'
FRAMES = ('kept', 'empty', 'unclaimed')
LAYOUT = 'griffin-indent4'


def pretty(rows):
    return json.dumps(rows, ensure_ascii=False, indent=4, allow_nan=False).encode('utf-8')


def inventory(path, pin, limits, *, kept=1):
    claims = {sample: CoverageClaim(PLAN, sample, 'aerial', pin, n, f'independent/{sample}')
              for sample, n in (('kept', kept), ('empty', 0))}
    return read_annotation_inventory(path=path, plan_ref=PLAN, side='aerial', frame_refs=FRAMES,
                                     source_sha256=pin, coverage=claims, limits=limits)


def synthetic_scale_case(root, n=8192):
    """Generate one artificial table incrementally, then read it once with explicit bounds."""
    digest = sha256()
    path = root / 'synthetic-scale-annotation.json'
    size = 0
    with path.open('xb') as stream:
        def write(part):
            nonlocal size
            stream.write(part)
            digest.update(part)
            size += len(part)

        write(b'[\n')
        for i in range(n):
            ref = 'kept' if i in (0, n - 1) else 'unclaimed' if i == n // 2 else 'off-plan'
            row = annotation(ref, i, synthetic_note='synthetic payload ' * 24)
            write(b'\n'.join(b'    ' + line for line in pretty(row).split(b'\n')))
            write(b'\n' if i == n - 1 else b',\n')
        write(b']')
    limits = AnnotationLimits(size, 2048, n, 3, layout=LAYOUT)
    return inventory(path, digest.hexdigest(), limits, kept=2)


class GriffinAnnotationExportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'synthetic.json'

    def read(self, raw, *, keep=1, pin=None, **bounds):
        self.path.write_bytes(raw)
        limits = AnnotationLimits(**(dict(max_bytes=len(raw), max_record_bytes=4096, max_records=12,
                                          max_retained=8, chunk_bytes=7, layout=LAYOUT) | bounds))
        return inventory(self.path, sha256(raw).hexdigest() if pin is None else pin, limits, kept=keep)

    def test_parity_with_generic_reader_including_original_record_digest(self):
        rows = [annotation('off-plan', 0),
                annotation('kept', 1, attribute_tokens=['尾巴\\\" { ]', {'nested': [1., {'a': 'b'}]}]),
                annotation('unclaimed', 2), annotation('kept', 3)]
        for raw in (pretty(rows), pretty(rows).replace(b'\n', b'\r\n') + b'\r\n\t '):
            full = self.read(raw, keep=2, layout='array')
            for chunk in (1, 7, 41, 65536):
                with self.subTest(crlf=b'\r' in raw, chunk=chunk):
                    self.assertEqual(self.read(raw, keep=2, chunk_bytes=chunk), full)
            kept, empty, unclaimed = full.frames
            self.assertEqual([r.record_index for r in kept.annotations], [1, 3])
            self.assertEqual((empty.annotations, unclaimed.annotations), ((), None))
            self.assertEqual(unclaimed.observed_count, 1)
            self.assertEqual((full.bytes_read, full.rows_read), (len(raw), 4))

    def test_empty_export_needs_independent_coverage(self):
        result = self.read(b'[]\n', keep=0, max_records=0, max_retained=0)
        self.assertEqual(result.rows_read, 0)
        self.assertEqual([r.annotations for r in result.frames], [(), (), None])
        with self.assertRaisesRegex(ValueError, 'coverage count'):
            self.read(b'[]')

    def test_suffix_must_be_read_pinned_and_closed_after_last_planned_row(self):
        raw = pretty([annotation('kept', 1), annotation('off-plan', 2)])
        modified = raw.replace(b'annotation_off-plan_2', b'annotation_off-plan_9')
        self.assertEqual(len(modified), len(raw))
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.read(modified, pin=sha256(raw).hexdigest())
        for bad in (raw[:-1], raw + b'\ntrue', raw[:-2] + b',\n]',
                    raw.replace(b'    },\n    {', b'    }\n    {')):
            with self.subTest(tail=bad[-24:]), self.assertRaises(ValueError):
                self.read(bad)

    def test_strict_record_decode_also_applies_to_off_plan_rows(self):
        raw = pretty([annotation('kept', 1), annotation('off-plan', 2, extra='MAGIC')])
        invalid = (b'"\xff"', b'"\\ud800"', b'NaN', b'1e309', b'{"same":1,"\\u0073ame":2}',
                   b'[' * 64 + b'0' + b']' * 64)
        for field in invalid:
            with self.subTest(field=field[:32]), self.assertRaises(ValueError):
                self.read(raw.replace(b'"MAGIC"', field))
        # Exactly 64 containers inside a single record, including its outer object.
        valid = raw.replace(b'"MAGIC"', b'[' * 63 + b'0' + b']' * 63)
        self.assertEqual(self.read(valid).rows_read, 2)
        with self.assertRaisesRegex(ValueError, 'sample token'):
            self.read(raw.replace(b'"sample_token": "off-plan"', b'"sample_other": "off-plan"'))

    def test_enforces_individual_limits_without_dropping_late_records(self):
        planned = annotation('kept', 1)
        larger = annotation('off-plan', 2, long_field='another line ' * 80)
        raw = pretty([planned, larger])
        # The byte pin covers newline and indentation; the individual hash/limit
        # covers exactly opening through closing brace, not the leading indent or comma.
        width = 4 * pretty(larger).count(b'\n') + len(pretty(larger))
        self.assertEqual(self.read(raw, max_record_bytes=width, max_records=2, max_retained=1).rows_read, 2)
        for bounds in (dict(max_bytes=len(raw) - 1), dict(max_records=1), dict(max_retained=0),
                       dict(max_record_bytes=width - 1)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                self.read(raw, **bounds)

    def test_layout_requires_an_explicit_choice_and_does_not_guess_or_fallback(self):
        compact = json.dumps([annotation('kept', 1)], separators=(',', ':')).encode()
        self.assertEqual(self.read(compact, layout='array').rows_read, 1)
        with self.assertRaises(ValueError):
            self.read(compact)
        with self.assertRaises(ValueError):
            self.read(pretty([annotation('kept', 1)]), layout='not-a-format')

    def test_multi_megabyte_artificial_table_with_three_retained_rows(self):
        result = synthetic_scale_case(self.path.parent)
        self.assertGreater(result.bytes_read, 7 * 1024 * 1024)
        self.assertEqual(result.rows_read, 8192)
        self.assertEqual([r.observed_count for r in result.frames], [2, 0, 1])
        self.assertEqual([r.record_index for r in result.frames[0].annotations], [0, 8191])
        self.assertEqual(result.frames[1].annotations, ())
        self.assertIsNone(result.frames[2].annotations)


if __name__ == '__main__':
    unittest.main(verbosity=2)
