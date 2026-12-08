"""Aggregate post-publication R-E scores on an independently fixed scene roster.

This in-memory layer checks plan/scene/frame coverage and count consistency. It
trusts the per-scene scorer for frozen graph, publication and reference checks;
it does not read files or infer the roster from the scores received.
"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, get_args

from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding

from .paired_evaluation import Arm, FrameScore, PairCounts, PlanScore, SlotScore, Status


CoverageStatus = Status | Literal['scene_score_missing']
_SCORE_STATUSES = get_args(Status)


@dataclass(frozen=True, slots=True)
class PlannedScene:
    scene_ref: str
    plan_ref: str
    frame_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FrameCoverage:
    frame_ref: str
    baseline: CoverageStatus
    relation: CoverageStatus


@dataclass(frozen=True, slots=True)
class SceneCoverage:
    scene_ref: str
    plan_ref: str
    frames: tuple[FrameCoverage, ...]


@dataclass(frozen=True, slots=True)
class PlanRollup:
    plan_ref: str
    scenes: tuple[SceneCoverage, ...]
    baseline_scored_slots: int
    relation_scored_slots: int
    baseline_total: PairCounts | None
    relation_total: PairCounts | None

    @property
    def planned_frames(self) -> int:
        return sum(len(scene.frames) for scene in self.scenes)

    @property
    def planned_arm_slots(self) -> int:
        return 2 * self.planned_frames

    @property
    def delta_counts(self) -> tuple[int, int, int] | None:
        base, rel = self.baseline_total, self.relation_total
        if base is None or rel is None:
            return None
        return rel.tp - base.tp, rel.fp - base.fp, rel.fn - base.fn

    @property
    def delta_micro_f1(self) -> float | None:
        if self.baseline_total is None or self.relation_total is None:
            return None
        base, rel = self.baseline_total.f1, self.relation_total.f1
        return rel - base if base is not None and rel is not None else None


def _identifier(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _index_roster(planned_scenes: Iterable[PlannedScene]) -> dict[str, PlannedScene]:
    roster: dict[str, PlannedScene] = {}
    subplans: set[str] = set()
    for scene in planned_scenes:
        if (not isinstance(scene, PlannedScene) or not _identifier(scene.scene_ref)
                or not _identifier(scene.plan_ref) or scene.scene_ref in roster or scene.plan_ref in subplans):
            raise ValueError('the roster requires unique scene and subplan identifiers')
        refs = scene.frame_refs
        if type(refs) is not tuple or not refs or not all(map(_identifier, refs)) or len(set(refs)) != len(refs):
            raise ValueError('each scene requires a frozen, nonempty roster of distinct frames')
        roster[scene.scene_ref] = scene
        subplans.add(scene.plan_ref)
    if not roster:
        raise ValueError('a rollup roster must not be empty')
    return roster


def _checked_frames(scene: PlannedScene, score: PlanScore) -> Iterable[FrameScore]:
    if not isinstance(score, PlanScore) or score.plan_ref != scene.plan_ref:
        raise ValueError(f'score does not belong to the subplan for {scene.scene_ref!r}')
    if type(score.frames) is not tuple or len(score.frames) != len(scene.frame_refs):
        raise ValueError(f'score does not cover the frame roster for {scene.scene_ref!r}')
    for expected, frame in zip(scene.frame_refs, score.frames):
        if (not isinstance(frame, FrameScore) or not isinstance(frame.binding, ReferenceBinding)
                or frame.binding.protocol_ref != scene.plan_ref or frame.frame_ref != expected):
            raise ValueError(f'score frame order or binding does not match {scene.scene_ref!r}')
        yield frame


def _checked_counts(slot: SlotScore, gt_total: int | None) -> PairCounts | None:
    if not isinstance(slot, SlotScore) or slot.status not in _SCORE_STATUSES:
        raise ValueError('expected a per-scene frame-arm score')
    counts = slot.counts
    if slot.status != 'scored':
        if counts is not None:
            raise ValueError('an unscored slot cannot supply counts')
        return None
    if (not isinstance(counts, PairCounts) or type(gt_total) is not int
            or any(type(n) is not int or n < 0 for n in (counts.tp, counts.fp, counts.fn))
            or counts.tp + counts.fn != gt_total):
        raise ValueError('a scored slot requires nonnegative integer counts with TP + FN equal to complete GT')
    return counts


def _complete_total(counts: list[PairCounts], planned: int) -> PairCounts | None:
    if len(counts) != planned:
        return None
    return PairCounts(sum(c.tp for c in counts), sum(c.fp for c in counts), sum(c.fn for c in counts))


def rollup_plan(*, plan_ref: str, planned_scenes: Iterable[PlannedScene],
                scores: Mapping[str, PlanScore]) -> PlanRollup:
    """Retain all planned slots, in roster order, even with no submission.

    Missing scene scores say nothing about publication. For submitted scenes,
    preserve the exact frame-arm statuses and sum checked counts from scored
    slots, not cached scene totals. An arm total needs full coverage of that arm.
    """
    if not _identifier(plan_ref) or not isinstance(scores, Mapping):
        raise ValueError('expected a rollup identifier and scores keyed by scene')
    roster = _index_roster(planned_scenes)
    if any(key not in roster for key in scores):
        raise ValueError('score for a scene outside the rollup roster')

    coverage = []
    counts: dict[Arm, list[PairCounts]] = {'baseline': [], 'relation': []}
    for scene in roster.values():
        rows = []
        if scene.scene_ref not in scores:
            rows.extend(FrameCoverage(ref, 'scene_score_missing', 'scene_score_missing') for ref in scene.frame_refs)
        else:
            for frame in _checked_frames(scene, scores[scene.scene_ref]):
                for arm in counts:
                    pair_counts = _checked_counts(getattr(frame, arm), frame.gt_total)
                    if pair_counts is not None:
                        counts[arm].append(pair_counts)
                rows.append(FrameCoverage(frame.frame_ref, frame.baseline.status, frame.relation.status))
        coverage.append(SceneCoverage(scene.scene_ref, scene.plan_ref, tuple(rows)))

    baseline, relation = counts['baseline'], counts['relation']
    planned = sum(len(scene.frame_refs) for scene in roster.values())
    return PlanRollup(plan_ref, tuple(coverage), len(baseline), len(relation),
                      _complete_total(baseline, planned), _complete_total(relation, planned))
