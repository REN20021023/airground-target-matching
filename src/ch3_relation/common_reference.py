"""Assemble R-E's common reference on the evaluation side, after publication.

The caller supplies the independently paired samples, identity scope and
source pins. This checks declared bindings, not the origin of the coverage,
real sample alignment, projection correctness, or publication chronology.
"""
from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
import re

from tools.thesis_analysis.offline_endpoint_truth_reference import (
    CompleteTruthClaim, EndpointClaim, ReferenceBinding, SCHEMA, Side,
)

from .annotation_inventory import AnnotationInventory, AnnotationRow, FrameInventory
from .paired_evaluation import CommonReference, PlannedFrame
from .side_link import BevBox, link_side


@dataclass(frozen=True, slots=True)
class FramePair:
    binding: ReferenceBinding
    ground_sample_ref: str
    aerial_sample_ref: str


@dataclass(frozen=True, slots=True)
class ReferencePlan:
    """One release/scene with a shared instance ID convention, declared by the caller."""
    plan_ref: str
    identity_scope_ref: str
    ground_source_sha256: str
    aerial_source_sha256: str
    min_iou: float
    frames: tuple[FramePair, ...]


@dataclass(frozen=True, slots=True)
class SideProjection:
    binding: ReferenceBinding
    side: Side
    sample_ref: str
    source_sha256: str
    evidence_ref: str
    prediction_boxes: Mapping[str, BevBox]
    annotation_boxes: Mapping[str, BevBox] | None


def _identifier(value):
    return type(value) is str and bool(value.strip())


def _check_inventory(plan, side, inventory):
    pin = getattr(plan, f'{side}_source_sha256')
    samples = tuple(getattr(pair, f'{side}_sample_ref') for pair in plan.frames)
    if not all(map(_identifier, samples)) or len(set(samples)) != len(samples):
        raise ValueError('each planned frame must have a distinct source sample on that side')
    if (type(pin) is not str or re.fullmatch(r'[0-9a-f]{64}', pin) is None
            or type(inventory) is not AnnotationInventory
            or (inventory.plan_ref, inventory.side, inventory.source_sha256) != (plan.plan_ref, side, pin)
            or type(inventory.frames) is not tuple or len(inventory.frames) != len(samples)
            or any(type(row) is not FrameInventory or row.frame_ref != sample
                   for row, sample in zip(inventory.frames, samples))):
        raise ValueError('annotation inventory does not match the planned side, source and ordered samples')


def _instance_ids(frame):
    # Check completeness without requiring any prediction or annotation projection.
    rows = frame.annotations
    if type(frame.observed_count) is not int or frame.observed_count < 0:
        raise ValueError('invalid observed annotation count')
    if rows is None and frame.coverage_ref is None:
        return None
    if (type(rows) is not tuple or len(rows) != frame.observed_count or not _identifier(frame.coverage_ref)
            or any(type(row) is not AnnotationRow or not _identifier(row.instance_token)
                   or not _identifier(row.token) for row in rows)):
        raise ValueError('inconsistent annotation coverage')
    identities = {row.instance_token for row in rows}
    if len(identities) != len(rows) or len({row.token for row in rows}) != len(rows):
        raise ValueError('duplicate annotation or instance in a coverage-qualified sample')
    return identities


def _add_side_claims(*, plan, frame, binding, side, inventory, projection, links, evidence):
    pin = getattr(plan, f'{side}_source_sha256')
    if (type(projection) is not SideProjection
            or (projection.binding, projection.side, projection.sample_ref, projection.source_sha256)
            != (binding, side, inventory.frame_ref, pin) or not _identifier(projection.evidence_ref)):
        raise ValueError('projection does not match the planned evaluation binding and source sample')
    assigned = link_side(endpoint_ids=getattr(frame, side), prediction_boxes=projection.prediction_boxes,
                         frame=inventory, annotation_boxes=projection.annotation_boxes, min_iou=plan.min_iou)
    if assigned is None:
        return
    for link in assigned:
        locator = json.dumps(('re-side-link-v1', plan.identity_scope_ref, side, pin, inventory.frame_ref,
                              inventory.coverage_ref, projection.evidence_ref, float(plan.min_iou).hex(),
                              link.endpoint_id, link.annotation_token), ensure_ascii=True, separators=(',', ':'))
        unit = link.instance_token
        state = 'no_link' if unit is None else 'linked'
        row = dict(state=state, evidence_ref=locator)
        if unit is not None:
            row['unit'] = unit
        links[link.endpoint_id] = row
        evidence[locator] = EndpointClaim(binding, side, link.endpoint_id, state, unit)


def assemble_common_references(*, plan: ReferencePlan, frames: tuple[PlannedFrame, ...],
                               ground_inventory: AnnotationInventory, aerial_inventory: AnnotationInventory,
                               ground_projections: Mapping[str, SideProjection],
                               aerial_projections: Mapping[str, SideProjection]) -> dict[str, CommonReference]:
    """Build one reference per planned frame without taking any arm's matching.

    Frame keys in each projection map are the logical plan frame keys, not the
    side-specific annotation samples. Omitted projections leave that side's
    endpoints unknown even when its full annotation inventory is available.
    Both sides need coverage for complete truth; neither side's assignments
    define that truth. Wrong bindings or supplied but inconsistent projections
    raise rather than generating claims.
    """
    if (type(plan) is not ReferencePlan or not _identifier(plan.plan_ref) or not _identifier(plan.identity_scope_ref)
            or type(plan.min_iou) not in (int, float) or not 0. < plan.min_iou <= 1.
            or type(frames) is not tuple or not frames or type(plan.frames) is not tuple
            or len(plan.frames) != len(frames)):
        raise ValueError('expected a nonempty independent reference plan and an explicit IoU threshold')
    frame_refs = set()
    for pair, frame in zip(plan.frames, frames, strict=True):
        if (type(pair) is not FramePair or type(frame) is not PlannedFrame or frame.frame_ref in frame_refs
                or pair.binding != ReferenceBinding(plan.plan_ref, frame.frame_ref, frame.graph_ref,
                                                   frame.truth_evidence_ref)):
            raise ValueError('evaluation plan does not match the ordered frozen frame bindings')
        frame_refs.add(frame.frame_ref)

    sides = ('ground', 'aerial')
    inventories = (ground_inventory, aerial_inventory)
    projections = (ground_projections, aerial_projections)
    for side, inventory, supplied in zip(sides, inventories, projections, strict=True):
        _check_inventory(plan, side, inventory)
        if not isinstance(supplied, Mapping) or not supplied.keys() <= frame_refs:
            raise ValueError('projections must be indexed by planned logical frame only')

    references = {}
    for pair, frame, ground, aerial in zip(plan.frames, frames, ground_inventory.frames, aerial_inventory.frames,
                                           strict=True):
        binding = pair.binding
        g_ids, a_ids = _instance_ids(ground), _instance_ids(aerial)
        # Same declared identity namespace, same paired frame: use *all* shared
        # IDs, even when neither side has a prediction for one of them.
        truth = None if g_ids is None or a_ids is None else tuple((unit, unit) for unit in sorted(g_ids & a_ids))
        truth_claim = None if truth is None else CompleteTruthClaim(binding, truth)
        payload = dict(schema=SCHEMA, binding=asdict(binding), truth_pairs=truth, ground_links={}, aerial_links={})
        evidence = {}
        for side, row, supplied in zip(sides, (ground, aerial), projections, strict=True):
            if frame.frame_ref in supplied:
                _add_side_claims(plan=plan, frame=frame, binding=binding, side=side, inventory=row,
                                 projection=supplied[frame.frame_ref], links=payload[f'{side}_links'], evidence=evidence)
        references[frame.frame_ref] = CommonReference(payload, evidence, truth_claim)
    return references
