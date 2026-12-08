"""Read and score already-published R-E arms with one independent reference.

Read-only: no default paths, graph solving, publication or result writes. File
pins and declared bindings are checked; they cannot certify the independent
origin of coverage, poses, categories, or the underlying physical geometry.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tools.thesis_analysis.offline_endpoint_truth_reference import ReferenceBinding

from .annotation_inventory import AnnotationLimits, CoverageClaim, read_annotation_inventory
from .common_reference import FramePair, ReferencePlan, assemble_common_references
from .evaluation_metadata import MetadataSources, load_evaluation_metadata
from .evaluation_projection import LEGACY_LIDAR_BOX7, project_evaluation_side
from .paired_evaluation import PlanScore, score_plan
from .publish_current_graph import PublicationPlan, load_scoring_readback


@dataclass(frozen=True, slots=True)
class SideEvaluationInputs:
    annotation_path: Path
    coverage: Mapping[str, CoverageClaim]  # By independently planned side sample.
    annotation_limits: AnnotationLimits
    metadata: MetadataSources


def _truth_versions(publication_plan, reference_plan):
    if (type(publication_plan) is not PublicationPlan or type(reference_plan) is not ReferencePlan
            or reference_plan.plan_ref != publication_plan.plan_ref or type(reference_plan.frames) is not tuple
            or any(type(pair) is not FramePair or type(pair.binding) is not ReferenceBinding
                   or pair.binding.protocol_ref != publication_plan.plan_ref for pair in reference_plan.frames)
            or tuple(pair.binding.frame_ref for pair in reference_plan.frames) != publication_plan.frame_refs):
        raise ValueError('independent reference plan must match the complete ordered publication plan')
    return {pair.binding.frame_ref: pair.binding.truth_evidence_ref for pair in reference_plan.frames}


def _load_side(*, plan, readback, side, inputs, times, prediction_encoding):
    frames = readback.frames
    metadata = load_evaluation_metadata(plan=plan, frames=frames, side=side, nominal_timestamps_us=times,
                                        sources=inputs.metadata)
    inventory = read_annotation_inventory(path=inputs.annotation_path, plan_ref=plan.plan_ref, side=side,
                                          frame_refs=tuple(getattr(pair, f'{side}_sample_ref') for pair in plan.frames),
                                          source_sha256=getattr(plan, f'{side}_source_sha256'),
                                          coverage=inputs.coverage, limits=inputs.annotation_limits)
    projections = {}
    for pair, frame, row in zip(plan.frames, frames, readback.snapshot_rows, strict=True):
        projection = project_evaluation_side(pair=pair, frame=frame, side=side, snapshot_frame=row,
                                              inventory=inventory, pose=metadata.keyframes[frame.frame_ref],
                                              categories=metadata.categories, prediction_encoding=prediction_encoding)
        if projection is not None:
            projections[frame.frame_ref] = projection
    return inventory, projections


def score_published_files(*, snapshot_path: Path, publication_plan: PublicationPlan, publication_path: Path,
                          publication_sha256: str, reference_plan: ReferencePlan, ground: SideEvaluationInputs,
                          aerial: SideEvaluationInputs, prediction_encoding: str) -> PlanScore:
    """Use one verified snapshot read for scoring graphs, nominal times and boxes.

    The reference plan supplies the side-specific sample pairs and evidence
    versions, not the arm outputs. Each side's metadata and annotations build
    its projection. Full shared truth is independent of those projections
    and of any selected edge. The scorer preserves unscored and unpublished
    slots in the original plan; callers cannot supply replacement frame rows.
    """
    versions = _truth_versions(publication_plan, reference_plan)
    if prediction_encoding != LEGACY_LIDAR_BOX7:
        raise ValueError('expected the explicit supported saved prediction encoding')
    side_inputs = (('ground', ground), ('aerial', aerial))
    for side, inputs in side_inputs:
        if (type(inputs) is not SideEvaluationInputs or not isinstance(inputs.annotation_path, Path)
                or type(inputs.metadata) is not MetadataSources or inputs.metadata.side != side):
            raise ValueError('expected explicit annotation and metadata inputs on the planned side')
    readback = load_scoring_readback(snapshot_path=snapshot_path, plan=publication_plan,
                                      publication_path=publication_path, publication_sha256=publication_sha256,
                                      truth_evidence_refs=versions)
    times = {frame.frame_ref: row['nominal_timestamp_us']
             for frame, row in zip(readback.frames, readback.snapshot_rows, strict=True)}
    (g_inventory, g_projections), (a_inventory, a_projections) = (
        _load_side(plan=reference_plan, readback=readback, side=side, inputs=inputs, times=times,
                   prediction_encoding=prediction_encoding) for side, inputs in side_inputs
    )
    references = assemble_common_references(plan=reference_plan, frames=readback.frames,
                                             ground_inventory=g_inventory, aerial_inventory=a_inventory,
                                             ground_projections=g_projections, aerial_projections=a_projections)
    return score_plan(plan_ref=reference_plan.plan_ref, frames=readback.frames,
                      publications=readback.publications, references=references)
