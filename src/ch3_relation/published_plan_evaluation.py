"""Score already-published scenes against an independent, ordered file plan.

This entry point takes explicit artifacts, not a dataset, CLI or run directory.
It neither freezes predictions nor republishes the arms. Callers are responsible
for independent pins and references; this layer checks their declared bindings.
"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .common_reference import ReferencePlan
from .paired_evaluation import PlanScore
from .plan_rollup import PlanRollup, PlannedScene, _identifier, _index_roster, rollup_plan
from .publish_current_graph import PublicationPlan
from .published_evaluation import SideEvaluationInputs, score_published_files


@dataclass(frozen=True, slots=True)
class PlannedFileScene(PlannedScene):
    """A roster entry; an unsubmitted scene need not have a frozen snapshot yet."""

    snapshot_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class SceneEvaluationFiles:
    snapshot_path: Path
    publication_path: Path
    publication_sha256: str  # Supplied externally, not calculated from the submission here.
    reference_plan: ReferencePlan
    ground: SideEvaluationInputs
    aerial: SideEvaluationInputs
    prediction_encoding: str


def score_published_plan(*, plan_ref: str, planned_scenes: Iterable[PlannedFileScene],
                         scene_files: Mapping[str, SceneEvaluationFiles]) -> PlanRollup:
    """Read only submitted scenes, preserving every slot of the independent roster.

    Only an absent scene entry is reported as ``scene_score_missing``. Invalid
    or unreadable supplied artifacts raise; a scored scene preserves the status
    supplied by the individual file evaluator, including unqualified slots.
    """
    scenes = tuple(planned_scenes)
    if (not _identifier(plan_ref) or not isinstance(scene_files, Mapping)
            or any(type(scene) is not PlannedFileScene for scene in scenes)):
        raise ValueError('expected an independent file plan and files keyed by scene')
    roster = _index_roster(scenes)
    if any(scene_ref not in roster for scene_ref in scene_files):
        raise ValueError('submitted files for a scene outside the plan roster')

    scores: dict[str, PlanScore] = {}
    for scene in scenes:
        if scene.scene_ref not in scene_files:
            continue
        files = scene_files[scene.scene_ref]
        if (type(files) is not SceneEvaluationFiles or not isinstance(files.snapshot_path, Path)
                or not isinstance(files.publication_path, Path)):
            raise ValueError(f'expected explicit evaluation files for {scene.scene_ref!r}')
        if scene.snapshot_sha256 is None:
            raise ValueError(f'submitted scene requires a planned snapshot SHA-256: {scene.scene_ref!r}')
        publication_plan = PublicationPlan(scene.plan_ref, scene.snapshot_sha256, scene.frame_refs)
        scores[scene.scene_ref] = score_published_files(
            snapshot_path=files.snapshot_path, publication_plan=publication_plan,
            publication_path=files.publication_path, publication_sha256=files.publication_sha256,
            reference_plan=files.reference_plan, ground=files.ground, aerial=files.aerial,
            prediction_encoding=files.prediction_encoding,
        )
    return rollup_plan(plan_ref=plan_ref, planned_scenes=scenes, scores=scores)
