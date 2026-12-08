"""Exercise plan-level scoring on two tiny, already-published artificial scenes."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding

from .common_reference import FramePair, ReferencePlan
from .evaluation_projection import LEGACY_LIDAR_BOX7
from .paired_evaluation import PairCounts, PlannedFrame
from .publish_current_graph import PublicationPlan, publish_current_graph
from .smoke_r_e import REJECT_A, REJECT_G, SIDES, _SceneFixture, _TOY_PARAMETERS, _freeze, _side_reference


SCENES = ('toy-a', 'toy-b')
FRAME = 'same-local-frame'


def _published_scene(root, scene, truth_count):
    # No prediction endpoints; these distinct shared identities must all be FNs.
    truth = tuple((f'unit-{i}', 'car', (10. * i, 0., 0.)) for i in range(truth_count))
    fixture = _SceneFixture(f'plan-{scene}', scene, f'cached-{scene}', (FRAME,), (100_000,), (),
                            {side: (truth,) for side in SIDES}, (truth_count,), reference_prefix=scene)
    root.mkdir()
    snapshot_path = _freeze(root, fixture)
    snapshot_sha256 = sha256(snapshot_path.read_bytes()).hexdigest()
    plan = PublicationPlan(fixture.plan_ref, snapshot_sha256, fixture.frame_refs)
    publication_path = root / 'publication.json'
    pin = publish_current_graph(snapshot_path=snapshot_path, plan=plan, parameters=_TOY_PARAMETERS,
                                geometry={}, out=publication_path)
    ground, aerial = (_side_reference(root, side, (f'{side}-ann',), fixture, annotation_layout='array')
                      for side in SIDES)
    frame = PlannedFrame(FRAME, (), (), (), REJECT_G, REJECT_A, f'{scene}/truth-v1')
    binding = ReferenceBinding(plan.plan_ref, FRAME, frame.graph_ref, frame.truth_evidence_ref)
    reference = ReferencePlan(plan.plan_ref, fixture.scope, ground.metadata.annotation_sha256,
                              aerial.metadata.annotation_sha256, .75,
                              (FramePair(binding, 'ground-ann', 'aerial-ann'),))
    return plan, dict(snapshot_path=snapshot_path, publication_path=publication_path, publication_sha256=pin,
                      reference_plan=reference, ground=ground, aerial=aerial, prediction_encoding=LEGACY_LIDAR_BOX7)


class PublishedPlanEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = TemporaryDirectory(prefix='rjy-re-readonly-plan-test-')
        cls.addClassCleanup(work.cleanup)
        cls.root = Path(work.name)
        cls.published = {scene: _published_scene(cls.root / scene, scene, truth_count)
                         for scene, truth_count in zip(SCENES, (1, 2), strict=True)}

    def setUp(self):
        try:
            from .published_plan_evaluation import PlannedFileScene, SceneEvaluationFiles, score_published_plan
        except ModuleNotFoundError as exc:
            if exc.name != f'{__package__}.published_plan_evaluation':
                raise
            self.fail('read-only multi-scene file scoring entry point not implemented')
        self.score_plan = score_published_plan
        self.roster = tuple(PlannedFileScene(scene, plan.plan_ref, plan.frame_refs, plan.snapshot_sha256)
                            for scene, (plan, _) in self.published.items())
        self.files = {scene: SceneEvaluationFiles(**self.published[scene][1]) for scene in reversed(SCENES)}

    def score(self, **overrides):
        args = dict(plan_ref='toy-independent-plan', planned_scenes=self.roster, scene_files=self.files)
        return self.score_plan(**(args | overrides))

    def test_same_local_frame_in_two_approved_scenes_contributes_both_denominators(self):
        report = self.score()
        self.assertEqual(report.plan_ref, 'toy-independent-plan')
        self.assertEqual([(s.scene_ref, s.plan_ref, s.frames[0].frame_ref) for s in report.scenes],
                         [('toy-a', 'plan-toy-a', FRAME), ('toy-b', 'plan-toy-b', FRAME)])
        self.assertEqual(report.planned_arm_slots, 4)
        self.assertEqual((report.baseline_scored_slots, report.relation_scored_slots), (2, 2))
        self.assertEqual((report.baseline_total, report.relation_total), (PairCounts(0, 0, 3), PairCounts(0, 0, 3)))
        self.assertEqual(report.delta_counts, (0, 0, 0))
        self.assertEqual(report.delta_micro_f1, 0.)

    def test_missing_scene_without_a_snapshot_stays_in_the_fixed_roster(self):
        report = self.score(planned_scenes=(replace(self.roster[0], snapshot_sha256=None), self.roster[1]),
                            scene_files={'toy-b': self.files['toy-b']})
        missing, scored = report.scenes
        self.assertEqual((missing.scene_ref, scored.scene_ref), SCENES)
        self.assertEqual((missing.frames[0].baseline, missing.frames[0].relation),
                         ('scene_score_missing', 'scene_score_missing'))
        self.assertEqual(report.planned_arm_slots, 4)
        self.assertEqual((report.baseline_scored_slots, report.relation_scored_slots), (1, 1))
        self.assertIsNone(report.baseline_total)
        self.assertIsNone(report.relation_total)
        self.assertIsNone(report.delta_counts)
        self.assertIsNone(report.delta_micro_f1)

    def test_submitted_bytes_cannot_supply_the_missing_snapshot_pin(self):
        with self.assertRaisesRegex(ValueError, 'snapshot'):
            self.score(planned_scenes=(replace(self.roster[0], snapshot_sha256=None), self.roster[1]))

    def test_another_scene_cannot_supply_the_same_local_frames_snapshot_or_publication(self):
        first, other = (self.files[scene] for scene in SCENES)
        swaps = (
            (replace(first, snapshot_path=other.snapshot_path), 'SHA-256 mismatch: prediction snapshot'),
            (replace(first, publication_path=other.publication_path, publication_sha256=other.publication_sha256),
             'publication is not bound'),
        )
        for files, reason in swaps:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.score(scene_files={'toy-a': files})

    def test_submitted_but_missing_publication_is_an_error_not_absence(self):
        files = replace(self.files['toy-a'], publication_path=self.root / 'not-submitted-here.json')
        with self.assertRaises(FileNotFoundError):
            self.score(scene_files={'toy-a': files})

    def test_off_roster_submission_is_rejected_without_opening_its_files(self):
        files = replace(self.files['toy-a'], snapshot_path=self.root / 'no-such-scene.json')
        with self.assertRaises(ValueError):
            self.score(scene_files={'outside-roster': files})

    def test_present_but_unqualified_reference_is_not_a_missing_scene(self):
        files = self.files['toy-b']
        no_coverage = replace(files, aerial=replace(files.aerial, coverage={}))
        report = self.score(scene_files=self.files | {'toy-b': no_coverage})
        frame, = report.scenes[1].frames
        self.assertEqual((frame.baseline, frame.relation), ('reference_unqualified', 'reference_unqualified'))
        self.assertEqual((report.baseline_scored_slots, report.relation_scored_slots), (1, 1))
        self.assertIsNone(report.delta_counts)

    def test_scoring_leaves_existing_artifacts_and_their_directory_tree_unchanged(self):
        def contents():
            return {p.relative_to(self.root): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                    for p in (self.root, *self.root.rglob('*'))}

        before = contents()
        self.score()
        self.assertEqual(contents(), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
