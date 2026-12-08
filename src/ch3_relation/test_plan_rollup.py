"""Exercise plan coverage with actual in-memory scores of artificial scenes."""
from dataclasses import asdict, replace
import unittest

from tools.thesis_analysis.offline_endpoint_truth_reference import (
    CompleteTruthClaim, EndpointClaim, ReferenceBinding, SCHEMA,
)

from .paired_evaluation import CommonReference, PairCounts, PlannedFrame, PublishedMatching, score_plan


def _reference(plan_ref, frame, truth, links=()):
    binding = ReferenceBinding(plan_ref, frame.frame_ref, frame.graph_ref, frame.truth_evidence_ref)
    payload = dict(schema=SCHEMA, binding=asdict(binding), truth_pairs=truth,
                   ground_links={}, aerial_links={})
    evidence = {}
    for side, endpoint, unit in links:
        loc = f'{frame.truth_evidence_ref}/{side}/{endpoint}'
        payload[f'{side}_links'][endpoint] = dict(state='linked', unit=unit, evidence_ref=loc)
        evidence[loc] = EndpointClaim(binding, side, endpoint, 'linked', unit)
    return CommonReference(payload, evidence, CompleteTruthClaim(binding, truth))


def _linked_scene(plan_ref):
    frame = PlannedFrame('f0', ('g',), ('a', 'distractor'), ((0, 0, 1.), (0, 1, 1.)),
                         2., 2., f'toy/{plan_ref}/f0/truth')
    outputs = (PublishedMatching(plan_ref, 'f0', frame.graph_ref, 'baseline', ((0, 1),)),
               PublishedMatching(plan_ref, 'f0', frame.graph_ref, 'relation', ((0, 0),)))
    # 'extra' exists on the aerial side only, so its selected edge is an FP.
    reference = _reference(plan_ref, frame, (('G', 'A'),),
                           (('ground', 'g', 'G'), ('aerial', 'a', 'A'), ('aerial', 'distractor', 'extra')))
    return score_plan(plan_ref=plan_ref, frames=(frame,), publications=outputs, references={'f0': reference})


def _empty_scene(plan_ref, *, frame_refs=('f0',), gt=1, arms=('baseline', 'relation'), supplied_reference=True):
    frames = tuple(PlannedFrame(ref, (), (), (), 2., 2., f'toy/{plan_ref}/{ref}/truth') for ref in frame_refs)
    outputs = tuple(PublishedMatching(plan_ref, frame.frame_ref, frame.graph_ref, arm, ())
                    for frame in frames for arm in arms)
    truth = tuple((f'G{i}', f'A{i}') for i in range(gt))
    references = {frame.frame_ref: _reference(plan_ref, frame, truth) for frame in frames} if supplied_reference else {}
    return score_plan(plan_ref=plan_ref, frames=frames, publications=outputs, references=references)


class PlanRollupTest(unittest.TestCase):
    def setUp(self):
        try:
            from .plan_rollup import PlannedScene, rollup_plan
        except ModuleNotFoundError as exc:
            if exc.name != f'{__package__}.plan_rollup':
                raise
            self.fail('plan-level scene coverage and rollup entry point not implemented')
        self.planned_scene = PlannedScene
        self.rollup = rollup_plan

    def test_missing_scene_is_not_dropped_or_counted_as_empty_output(self):
        scenes = (self.planned_scene('later', 'plan-b', ('f0', 'f1')),
                  self.planned_scene('ready', 'plan-a', ('f0',)))
        result = self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores={'ready': _linked_scene('plan-a')})
        self.assertEqual([scene.scene_ref for scene in result.scenes], ['later', 'ready'])
        missing, present = result.scenes
        self.assertEqual([(row.frame_ref, row.baseline, row.relation) for row in missing.frames],
                         [('f0', 'scene_score_missing', 'scene_score_missing'),
                          ('f1', 'scene_score_missing', 'scene_score_missing')])
        self.assertEqual((present.frames[0].baseline, present.frames[0].relation), ('scored', 'scored'))
        self.assertEqual(result.planned_arm_slots, 6)
        self.assertEqual((result.baseline_scored_slots, result.relation_scored_slots), (1, 1))
        self.assertIsNone(result.baseline_total)
        self.assertIsNone(result.relation_total)
        self.assertIsNone(result.delta_counts)
        self.assertIsNone(result.delta_micro_f1)

    def test_complete_micro_uses_pooled_counts_not_scene_mean_or_local_frame_key(self):
        scenes = (self.planned_scene('empty', 'plan-b', ('f0',)), self.planned_scene('linked', 'plan-a', ('f0',)))
        scores = {'linked': _linked_scene('plan-a'), 'empty': _empty_scene('plan-b', gt=4)}
        result = self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores=scores)
        self.assertEqual(result.plan_ref, 'toy-roster')
        self.assertEqual([(scene.scene_ref, scene.plan_ref, scene.frames[0].frame_ref) for scene in result.scenes],
                         [('empty', 'plan-b', 'f0'), ('linked', 'plan-a', 'f0')])
        self.assertEqual((result.planned_frames, result.planned_arm_slots), (2, 4))
        self.assertEqual((result.baseline_scored_slots, result.relation_scored_slots), (2, 2))
        self.assertEqual(result.baseline_total, PairCounts(0, 1, 5))
        self.assertEqual(result.relation_total, PairCounts(1, 0, 4))
        self.assertEqual(result.delta_counts, (1, -1, -1))
        self.assertAlmostEqual(result.delta_micro_f1, 1 / 3)

    def test_one_missing_arm_preserves_the_complete_other_arm_without_reporting_a_difference(self):
        scenes = (self.planned_scene('linked', 'plan-a', ('f0',)), self.planned_scene('empty', 'plan-b', ('f0',)))
        scores = {'linked': _linked_scene('plan-a'), 'empty': _empty_scene('plan-b', arms=('baseline',))}
        result = self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores=scores)
        self.assertEqual((result.baseline_scored_slots, result.relation_scored_slots), (2, 1))
        row, = result.scenes[1].frames
        self.assertEqual((row.baseline, row.relation), ('scored', 'not_published'))
        self.assertEqual(result.baseline_total, PairCounts(0, 1, 2))
        self.assertIsNone(result.relation_total)
        self.assertIsNone(result.delta_counts)
        self.assertIsNone(result.delta_micro_f1)

    def test_published_but_unscored_slots_retain_the_reference_reason(self):
        scenes = (self.planned_scene('published', 'plan-a', ('f0',)),)
        score = _empty_scene('plan-a', supplied_reference=False)
        result = self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores={'published': score})
        row, = result.scenes[0].frames
        self.assertEqual((row.baseline, row.relation), ('reference_missing', 'reference_missing'))
        self.assertEqual((result.baseline_scored_slots, result.relation_scored_slots), (0, 0))
        self.assertIsNone(result.delta_counts)

    def test_complete_zero_counts_do_not_define_a_micro_f1_difference(self):
        scenes = (self.planned_scene('a', 'plan-a', ('f0',)), self.planned_scene('b', 'plan-b', ('f0',)))
        scores = {'a': _empty_scene('plan-a', gt=0), 'b': _empty_scene('plan-b', gt=0)}
        result = self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores=scores)
        self.assertEqual((result.baseline_scored_slots, result.relation_scored_slots), (2, 2))
        self.assertEqual(result.baseline_total, PairCounts(0, 0, 0))
        self.assertEqual(result.relation_total, PairCounts(0, 0, 0))
        self.assertEqual(result.delta_counts, (0, 0, 0))
        self.assertIsNone(result.delta_micro_f1)

    def test_wrong_scene_plan_cannot_supply_the_same_frame_names(self):
        scenes = (self.planned_scene('a', 'plan-a', ('f0',)),)
        foreign = _empty_scene('plan-other')
        for report in (foreign, replace(foreign, plan_ref='plan-a')):
            with self.subTest(report=report), self.assertRaises(ValueError):
                self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores={'a': report})

    def test_truncated_reordered_or_extra_scene_frames_do_not_match_the_frozen_plan(self):
        scenes = (self.planned_scene('a', 'plan-a', ('f0', 'f1')),)
        for refs in (('f0',), ('f1', 'f0'), ('f0', 'f1', 'f2')):
            with self.subTest(refs=refs), self.assertRaises(ValueError):
                self.rollup(plan_ref='toy-roster', planned_scenes=scenes,
                            scores={'a': _empty_scene('plan-a', frame_refs=refs)})

    def test_duplicate_or_empty_plans_cannot_define_a_population(self):
        first = self.planned_scene('a', 'plan-a', ('f0',))
        for scenes in ((), (first, first), (first, self.planned_scene('a', 'plan-b', ('f0',))),
                       (first, self.planned_scene('b', 'plan-a', ('f0',))),
                       (self.planned_scene('a', 'plan-a', ('f0', 'f0')),),
                       (self.planned_scene('a', 'plan-a', ()),)):
            with self.subTest(scenes=scenes), self.assertRaises(ValueError):
                self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores={})

    def test_off_plan_score_is_not_silently_ignored(self):
        scenes = (self.planned_scene('a', 'plan-a', ('f0',)),)
        with self.assertRaises(ValueError):
            self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores={'extra': _empty_scene('plan-a')})

    def test_totals_are_recomputed_from_frame_counts_not_cached_scene_subtotals(self):
        scenes = (self.planned_scene('a', 'plan-a', ('f0',)),)
        score = replace(_linked_scene('plan-a'), baseline_total=None, relation_total=PairCounts(7, 0, 0))
        result = self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores={'a': score})
        self.assertEqual(result.baseline_total, PairCounts(0, 1, 1))
        self.assertEqual(result.relation_total, PairCounts(1, 0, 0))

    def test_slot_counts_must_agree_with_status_and_full_truth_denominator(self):
        scenes = (self.planned_scene('a', 'plan-a', ('f0',)),)
        score = _empty_scene('plan-a')
        frame, = score.frames
        for slot in (replace(frame.baseline, counts=PairCounts(0, 0, 0)),
                     replace(frame.baseline, status='not_published'),
                     replace(frame.baseline, counts=PairCounts(0, -1, 1))):
            bad = replace(score, frames=(replace(frame, baseline=slot),))
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                self.rollup(plan_ref='toy-roster', planned_scenes=scenes, scores={'a': bad})


if __name__ == '__main__':
    unittest.main(verbosity=2)
