"""Test the synthetic scene entry point, including the real file handoffs."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


class SceneSmokeTest(unittest.TestCase):
    def run_smoke(self, *args):
        return subprocess.run(
            [sys.executable, '-B', '-m', 'experiments_real.ch3_relation.smoke_r_e', *args],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=12,
        )

    def test_freeze_publish_and_score_the_same_complete_scene(self):
        result = self.run_smoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['scope'], 'synthetic_only')
        self.assertRegex(report['snapshot_sha256'], r'^[0-9a-f]{64}$')
        self.assertRegex(report['publication_sha256'], r'^[0-9a-f]{64}$')
        changed, withheld, empty = report['frames']
        self.assertEqual([f['frame_ref'] for f in report['frames']], ['toy-pred-1', 'toy-pred-2', 'toy-pred-3'])
        self.assertEqual([f['gt_total'] for f in report['frames']], [4, 4, 1])
        self.assertEqual(changed['frozen']['endpoint_counts'], {'ground': 3, 'aerial': 3})
        edges = changed['frozen']['legal_edges']
        self.assertEqual([edge[:2] for edge in edges], [[0, 0], [0, 1], [1, 0], [1, 1], [2, 2]])
        for edge in edges[:4]:
            self.assertAlmostEqual(edge[2], 2 ** .5)
        self.assertAlmostEqual(edges[4][2], 20 ** .5)
        self.assertEqual(changed['relation_status'], 'relation_selected')
        self.assertEqual(changed['candidate_count'], 2)
        self.assertEqual(changed['support_size'], 3)
        self.assertGreater(changed['gap'], .1)
        self.assertEqual(changed['baseline']['pairs'], [[0, 0], [1, 1], [2, 2]])
        self.assertEqual(changed['relation']['pairs'], [[0, 1], [1, 0], [2, 2]])
        self.assertEqual(changed['relation']['counts'], {'tp': 3, 'fp': 0, 'fn': 1})
        self.assertEqual(withheld['relation_status'], 'geometry_unqualified')
        self.assertEqual(withheld['candidate_count'], 2)
        self.assertIsNone(withheld['support_size'])
        self.assertIsNone(withheld['gap'])
        self.assertEqual(withheld['baseline']['pairs'], changed['baseline']['pairs'])
        self.assertEqual(withheld['relation'], withheld['baseline'])
        self.assertEqual(empty['relation_status'], 'single_candidate')
        for arm in ('baseline', 'relation'):
            self.assertEqual(empty[arm], {'pairs': [], 'status': 'scored', 'counts': {'tp': 0, 'fp': 0, 'fn': 1}})
        self.assertEqual(report['summary']['gt_total'], 9)
        self.assertEqual(report['summary']['baseline']['counts'], {'tp': 2, 'fp': 4, 'fn': 7})
        self.assertEqual(report['summary']['relation']['counts'], {'tp': 4, 'fp': 2, 'fn': 5})
        self.assertEqual(report['summary']['delta_counts'], [2, -2, -2])
        self.assertAlmostEqual(report['summary']['delta_micro_f1'], 4 / 15)

    def test_explicit_griffin_layout_scores_all_published_slots(self):
        result = self.run_smoke('--annotation-layout', 'griffin-indent4')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['scope'], 'synthetic_only')
        self.assertEqual([frame['gt_total'] for frame in report['frames']], [4, 4, 1])
        self.assertEqual(report['summary']['gt_total'], 9)
        for arm, counts in (('baseline', {'tp': 2, 'fp': 4, 'fn': 7}),
                            ('relation', {'tp': 4, 'fp': 2, 'fn': 5})):
            self.assertEqual([frame[arm]['status'] for frame in report['frames']], ['scored'] * 3)
            self.assertEqual(report['summary'][arm]['counts'], counts)
            self.assertEqual(report['frames'][-1][arm],
                             {'pairs': [], 'status': 'scored', 'counts': {'tp': 0, 'fp': 0, 'fn': 1}})

    def test_explicit_layout_refuses_compact_annotations_on_either_side(self):
        from . import smoke_r_e

        write = smoke_r_e._write
        for side in ('ground', 'aerial'):
            def write_compact(path, raw):
                if path.name == 'sample_annotation.json' and path.parent.name == f'reference-{side}':
                    self.assertTrue(raw.startswith(b'[\n    {\n'))
                    raw = (json.dumps(json.loads(raw), allow_nan=False, separators=(',', ':')) + '\n').encode()
                return write(path, raw)

            # Keep rows identical and re-pin their actual bytes via the normal writer.
            # The real reader must reject the framing, not fall back to the generic reader.
            with (self.subTest(side=side), patch.object(smoke_r_e, '_write', new=write_compact),
                  redirect_stdout(StringIO()) as output):
                with self.assertRaisesRegex(ValueError, 'Griffin indent=4 annotation array framing'):
                    smoke_r_e.main(['--annotation-layout', 'griffin-indent4'])
                self.assertEqual(output.getvalue(), '')

    def test_pinned_geometry_fixture_preserves_both_arms_and_full_reference(self):
        file_run = self.run_smoke('--geometry-input', 'pinned-file', '--annotation-layout', 'griffin-indent4')
        self.assertEqual(file_run.returncode, 0, file_run.stderr)
        memory_run = self.run_smoke('--geometry-input', 'memory')
        self.assertEqual(memory_run.returncode, 0, memory_run.stderr)
        from_file, from_memory = json.loads(file_run.stdout), json.loads(memory_run.stdout)
        self.assertNotEqual(from_file.pop('publication_sha256'), from_memory.pop('publication_sha256'))
        self.assertRegex(from_file['frames'][0].pop('geometry_ref'),
                         r'^sha256:[0-9a-f]{64}/toy-rigid-distance-fixture-v1$')
        self.assertEqual(from_memory['frames'][0].pop('geometry_ref'), 'toy-rigid-distance-fixture-v1')
        self.assertEqual(from_file, from_memory)
        self.assertEqual(from_file['summary']['gt_total'], 9)
        for arm in ('baseline', 'relation'):
            self.assertEqual([frame[arm]['status'] for frame in from_file['frames']], ['scored'] * 3)

    def test_pinned_geometry_smoke_does_not_ignore_a_stale_geometry_file_pin(self):
        from . import smoke_r_e

        write = smoke_r_e._write

        def write_then_change(path, raw):
            pin = write(path, raw)
            if path.name == 'geometry.json':
                with path.open('ab') as file:
                    file.write(b' ')
            return pin

        with (patch.object(smoke_r_e, '_write', new=write_then_change), redirect_stdout(StringIO()) as output):
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch: relation geometry'):
                smoke_r_e.main(['--geometry-input', 'pinned-file'])
            self.assertEqual(output.getvalue(), '')

    def test_geometry_input_never_takes_a_caller_path(self):
        result = self.run_smoke('--geometry-input', 'outside-the-synthetic-fixture.json')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('invalid choice', result.stderr)
        self.assertEqual(result.stdout, '')

    def test_rejects_a_caller_supplied_roster(self):
        result = self.run_smoke('--roster', 'outside-the-synthetic-fixture.json')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, '')


if __name__ == '__main__':
    unittest.main(verbosity=2)
