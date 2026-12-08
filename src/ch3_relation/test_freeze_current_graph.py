"""Exercise the prediction-only snapshot CLI on temporary synthetic files."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name('freeze_current_graph.py')


def encoded(value):
    return (json.dumps(value, separators=(',', ':')) + '\n').encode()


class FreezeCurrentGraphTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.output = self.root / 'snapshot.json'

    def fixtures(self, *, missing_row=False, wrong_time=False, wrong_sample=False,
                 wrong_endpoint=False, compact_cache=True):
        pins = {}

        def write(name, data):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            pins[name] = sha256(data).hexdigest()

        def detected(side, sample, i, label, x, y, z, height):
            return {'det_local_id': f'{side}:{sample}:{i}', 'class': label, 'score': .9,
                    'box7': [x, y, z, 2, 3, height, 0]}

        samples = ['sample_A', 'sample_B']
        timestamps = [1_000_000, 1_100_000]
        ground = [detected('ground', 'sample_A', 8 if wrong_endpoint else 0, 'car', 1, 2, 1, 4),
                  detected('ground', 'sample_A', 1, 'pedestrian', 1, 5, 1, 4)]
        aerial = [detected('aerial', 'sample_A', 0, 'car', 17, -1, 1, 2),
                  detected('aerial', 'sample_A', 1, 'car', 18, -1, 1, 2)]
        records = [
            {'sample_token': 'sample_wrong' if wrong_sample else 'sample_A', 'scene_token': 'scene_toy',
             'split': 'calib', 'ground': {'targets': ground}, 'aerial': {'targets': aerial},
             'gt_eval_only': {'untrusted_evaluator_value': 'DO-NOT-COPY-GT'}},
            {'sample_token': 'sample_B', 'scene_token': 'scene_toy', 'split': 'calib',
             'ground': {'targets': []},
             'aerial': {'targets': [detected('aerial', 'sample_B', 0, 'car', 0, 0, 0, 2)]},
             'gt_eval_only': {'arbitrary_evaluation_payload': ['DO-NOT-COPY-GT']}},
        ]
        kept = records[:1] if missing_row else records
        write('cache.jsonl', b''.join(encoded(r) if compact_cache else (json.dumps(r) + '\n').encode()
                                     for r in kept))
        sides = {}
        for side in ('ground', 'aerial'):
            base = f'tables/{side}'
            is_ground = side == 'ground'
            write(f'{base}/sensor.json', encoded([{'token': 'lidar', 'channel': 'LIDAR_TOP'}]))
            write(f'{base}/calibrated_sensor.json', encoded([
                {'token': 'cal', 'sensor_token': 'lidar',
                 'rotation': [0, 0, 0, 2] if is_ground else [1, 0, 0, 0],
                 'translation': [5, 1, 0] if is_ground else [0, 0, 0]},
            ]))
            write(f'{base}/ego_pose.json', encoded([
                {'token': f'pose{i}', 'timestamp': ts,
                 'rotation': [0, 1, 0, 0] if is_ground else [1, 0, 0, 0],
                 'translation': [10, -2, 5] if is_ground else [0, 0, 0]}
                for i, ts in enumerate(timestamps)
            ]))
            write(f'{base}/sample_data.json', encoded([
                {'sample_token': t, 'timestamp': ts + int(wrong_time and i == 0 and is_ground),
                 'is_key_frame': True, 'calibrated_sensor_token': 'cal', 'ego_pose_token': f'pose{i}'}
                for i, (t, ts) in enumerate(zip(samples, timestamps))
            ]))
            sides[side] = {'converted_directory': base, 'calibration_and_pose_channel': 'LIDAR_TOP',
                           'evaluator_only_annotations': f'{base}/sample_annotation.json'}

        roster = {'schema': 'griffin25m-re-development-roster-v1',
                  'release': 'toy_release', 'selection': {'kept_role': 'calib'},
                  'frame_columns': ['native_frame_id', 'shared_converted_sample_token',
                                    'converted_nominal_timestamp_us', 'saved_box_jsonl_line_1based'],
                  'sources': {'saved_box_jsonl': 'cache.jsonl', 'sides': sides, 'sha256': pins},
                  'scenes': [{'native_scene': 'ToyScene', 'converted_scene_token': 'scene_toy',
                              'planned_frame_pairs': 2,
                              'frames': [['000123', 'sample_A', 1_000_000, 1],
                                         ['000124', 'sample_B', 1_100_000, 2]]}]}
        raw = encoded(roster)
        self.roster = self.root / 'roster.json'
        self.roster.write_bytes(raw)
        self.roster_sha = sha256(raw).hexdigest()

    def freeze(self):
        return subprocess.run([sys.executable, '-I', '-B', str(SCRIPT),
                               '--root', str(self.root), '--roster', str(self.roster),
                               '--roster-sha256', self.roster_sha, '--scene', 'ToyScene',
                               '--reject-ground-m', '1', '--reject-aerial-m', '2',
                               '--out', str(self.output)], capture_output=True, text=True, timeout=8)

    def frozen(self):
        result = self.freeze()
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.output.read_text())

    def reject(self, reason):
        result = self.freeze()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertFalse(self.output.exists())

    def test_freezes_common_graph_and_keeps_zero_and_negative_benefit_legal_edges(self):
        self.fixtures()
        payload = self.frozen()
        frame = payload['frames'][0]
        # Ground box (1,2,1) has height 4: centre=(1,2,3). Cal Rz(pi)+(5,1,0)
        # gives (4,-1,3), then ego Rx(pi)+(10,-2,5) gives (14,-1,2).
        self.assertEqual(frame['ground'][0]['world_center_m'], [14., -1., 2.])
        self.assertEqual(frame['aerial'][0]['world_center_m'], [17., -1., 2.])
        self.assertEqual(frame['ground'][0]['box7_lidar'], [1., 2., 1., 2., 3., 4., 0.])
        self.assertEqual(frame['legal_edges'], [[0, 0, 3.], [0, 1, 4.]])
        self.assertEqual(payload['config']['reject_cost_m'], {'ground': 1., 'aerial': 2.})
        self.assertEqual(payload['roster_sha256'], self.roster_sha)

    def test_snapshot_does_not_need_annotation_files_or_include_evaluation_payload(self):
        self.fixtures()
        payload = self.frozen()
        for word in ('gt_eval_only', 'DO-NOT-COPY-GT', 'sample_annotation'):
            self.assertNotIn(word, self.output.read_text())
        self.assertEqual(len(payload['source_sha256']), 9)

    def test_accepts_json_whitespace_around_evaluation_key_without_exporting_it(self):
        self.fixtures(compact_cache=False)
        frame = self.frozen()['frames'][0]
        self.assertEqual(frame['legal_edges'], [[0, 0, 3.], [0, 1, 4.]])
        self.assertNotIn('DO-NOT-COPY-GT', self.output.read_text())

    def test_valid_empty_side_remains_in_the_fixed_frame_sequence(self):
        self.fixtures()
        frames = self.frozen()['frames']
        self.assertEqual([f['native_frame_id'] for f in frames], ['000123', '000124'])
        self.assertEqual(frames[1]['ground'], [])
        self.assertEqual(len(frames[1]['aerial']), 1)
        self.assertEqual(frames[1]['legal_edges'], [])

    def test_missing_cache_row_is_not_turned_into_an_empty_observation(self):
        self.fixtures(missing_row=True)
        self.reject('missing planned cache rows')

    def test_stale_cache_bytes_are_rejected_before_publishing(self):
        self.fixtures()
        with (self.root / 'cache.jsonl').open('ab') as fp:
            fp.write(b'{}\n')
        self.reject('SHA-256 mismatch')

    def test_wrong_lidar_timestamp_is_not_accepted_as_same_frame(self):
        self.fixtures(wrong_time=True)
        self.reject('timestamp mismatch')

    def test_wrong_cached_sample_cannot_fill_a_planned_frame_slot(self):
        self.fixtures(wrong_sample=True)
        self.reject('cache row key mismatch')

    def test_unverified_endpoint_order_does_not_relabel_graph_indices(self):
        self.fixtures(wrong_endpoint=True)
        self.reject('endpoint order mismatch')

    def test_existing_file_is_not_overwritten(self):
        self.fixtures()
        self.output.write_bytes(b'previous artifact')
        result = self.freeze()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('output already exists', result.stderr)
        self.assertEqual(self.output.read_bytes(), b'previous artifact')


if __name__ == '__main__':
    unittest.main(verbosity=2)
