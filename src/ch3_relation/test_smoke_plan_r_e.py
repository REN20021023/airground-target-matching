"""Exercise the actual temporary-file R-E chain through the plan rollup CLI."""
import json
from pathlib import Path
import subprocess
import sys
import unittest


class PlanFileSmokeTest(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, '-B', '-m', 'experiments_real.ch3_relation.smoke_plan_r_e', *args],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=12,
        )

    def read_report(self, *args):
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        return json.loads(result.stdout)

    def test_distinct_file_scenes_pool_complete_counts_instead_of_scene_f1(self):
        report = self.read_report()
        self.assertEqual(report['scope'], 'synthetic_only')
        self.assertEqual(report['case'], 'complete')
        rollup = report['rollup']
        first, second = rollup['scenes']
        self.assertNotEqual(first['plan_ref'], second['plan_ref'])
        self.assertEqual([row['frame_ref'] for row in first['frames']], ['toy-pred-1', 'toy-pred-2', 'toy-pred-3'])
        # Local frame names may coincide; the second scene has its own two missed objects.
        self.assertEqual(second['frames'], [{'frame_ref': 'toy-pred-3', 'baseline': 'scored', 'relation': 'scored'}])
        self.assertEqual((rollup['planned_frames'], rollup['planned_arm_slots']), (4, 8))
        self.assertEqual((rollup['baseline_scored_slots'], rollup['relation_scored_slots']), (4, 4))
        self.assertEqual(rollup['baseline_total'], {'tp': 2, 'fp': 4, 'fn': 9})
        self.assertEqual(rollup['relation_total'], {'tp': 4, 'fp': 2, 'fn': 7})
        self.assertEqual(rollup['delta_counts'], [2, -2, -2])
        self.assertAlmostEqual(rollup['delta_micro_f1'], 4 / 17)
        first_file, second_file = report['file_evidence']
        self.assertEqual([first_file['scene_ref'], second_file['scene_ref']], [first['scene_ref'], second['scene_ref']])
        for key in ('snapshot_sha256', 'publication_sha256'):
            self.assertRegex(first_file[key], r'^[0-9a-f]{64}$')
            self.assertRegex(second_file[key], r'^[0-9a-f]{64}$')
            self.assertNotEqual(first_file[key], second_file[key])
        self.assertEqual([f['gt_total'] for f in first_file['frames']], [4, 4, 1])
        changed = first_file['frames'][0]
        self.assertEqual(changed['relation_status'], 'relation_selected')
        self.assertNotEqual(changed['baseline'], changed['relation'])
        self.assertRegex(changed['geometry_ref'], r'^sha256:[0-9a-f]{64}/toy-rigid-distance-fixture-v1$')
        empty, = second_file['frames']
        self.assertEqual((empty['baseline'], empty['relation'], empty['gt_total']), ([], [], 2))

    def test_scene_without_a_submission_stays_in_the_independent_roster(self):
        report = self.read_report('--case', 'missing-scene')
        rollup = report['rollup']
        first, missing = rollup['scenes']
        self.assertEqual([s['scene_ref'] for s in report['file_evidence']], [first['scene_ref']])
        self.assertEqual(missing['frames'], [{'frame_ref': 'toy-pred-3',
                                             'baseline': 'scene_score_missing', 'relation': 'scene_score_missing'}])
        self.assertEqual((rollup['planned_frames'], rollup['planned_arm_slots']), (4, 8))
        self.assertEqual((rollup['baseline_scored_slots'], rollup['relation_scored_slots']), (3, 3))
        for key in ('baseline_total', 'relation_total', 'delta_counts', 'delta_micro_f1'):
            self.assertIsNone(rollup[key])

    def test_actual_search_cutoff_does_not_score_either_unpublished_arm(self):
        report = self.read_report('--case', 'search-limited')
        rollup = report['rollup']
        self.assertEqual(len(report['file_evidence']), 2)
        cutoffs = report['file_evidence'][0]['frames'][:2]
        for frame, coverage in zip(cutoffs, rollup['scenes'][0]['frames'][:2], strict=True):
            self.assertEqual(frame['search_status'], 'capacity_exceeded')
            self.assertEqual(frame['relation_status'], 'candidate_unverified')
            self.assertEqual((frame['baseline'], frame['relation']), (None, None))
            self.assertEqual((coverage['baseline'], coverage['relation']), ('not_published', 'not_published'))
        empty_frames = [artifact['frames'][-1] for artifact in report['file_evidence']]
        self.assertEqual([(r['baseline'], r['relation'], r['gt_total']) for r in empty_frames], [([], [], 1), ([], [], 2)])
        self.assertEqual((rollup['planned_frames'], rollup['planned_arm_slots']), (4, 8))
        self.assertEqual((rollup['baseline_scored_slots'], rollup['relation_scored_slots']), (2, 2))
        for key in ('baseline_total', 'relation_total', 'delta_counts', 'delta_micro_f1'):
            self.assertIsNone(rollup[key])

    def test_cli_does_not_accept_a_caller_supplied_roster_or_path(self):
        for arg in ('--roster', '--case'):
            with self.subTest(arg=arg):
                result = self.run_cli(arg, 'outside-the-artificial-fixture.json')
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, '')


if __name__ == '__main__':
    unittest.main(verbosity=2)
