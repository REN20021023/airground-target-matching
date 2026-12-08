"""R-E scoring of frozen publications on a nonempty, already fixed plan.

This in-memory boundary checks agreement with the supplied plan and graph, not
publication persistence, chronology, or the independent origin of the claims.
It does not read data, solve a graph, or create publications from decisions.
"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from typing import Literal

from tools.thesis_analysis.offline_endpoint_truth_reference import (
    CompleteTruthClaim, EdgeTruthView, EndpointClaim, ReferenceBinding, Side, derive_edge_truth,
)


Matching = tuple[tuple[int, int], ...]
Arm = Literal['baseline', 'relation']
Status = Literal['not_published', 'reference_missing', 'reference_invalid', 'reference_unqualified', 'scored']


def _identifier(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _metres(value: int | float) -> float:
    if type(value) not in (int, float):
        raise ValueError('metre costs must be nonnegative finite numbers')
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError('metre cost is outside float64 range') from exc
    if not isfinite(value) or value < 0.:
        raise ValueError('metre costs must be nonnegative finite numbers')
    return value


@dataclass(frozen=True, slots=True)
class PlannedFrame:
    """Frozen scoring projection, not the digest of the full observation artifact."""

    frame_ref: str
    ground: tuple[str, ...]
    aerial: tuple[str, ...]
    legal_edges: tuple[tuple[int, int, float], ...]
    reject_ground_m: float
    reject_aerial_m: float
    truth_evidence_ref: str
    graph_ref: str = field(init=False)

    def __post_init__(self):
        if not _identifier(self.frame_ref) or not _identifier(self.truth_evidence_ref):
            raise ValueError('frame and truth evidence identifiers are required')
        for endpoints in (self.ground, self.aerial):
            if (type(endpoints) is not tuple or not all(map(_identifier, endpoints))
                    or len(set(endpoints)) != len(endpoints)):
                raise ValueError('each frozen side must be a tuple of unique endpoint IDs')
        if type(self.legal_edges) is not tuple:
            raise ValueError('legal edges must be frozen as a tuple')
        reject_ground = _metres(self.reject_ground_m)
        reject_aerial = _metres(self.reject_aerial_m)
        if not isfinite(reject_ground + reject_aerial):
            raise ValueError('sum of rejection costs must be finite')

        seen, edges = set(), []
        for edge in self.legal_edges:
            if type(edge) is not tuple or len(edge) != 3:
                raise ValueError('legal edges must contain two indices and a cost')
            i, j, cost = edge
            if (type(i) is not int or type(j) is not int
                    or not (0 <= i < len(self.ground) and 0 <= j < len(self.aerial))):
                raise ValueError('legal edge endpoint outside the frozen graph')
            if (i, j) in seen:
                raise ValueError('duplicate legal edge')
            seen.add((i, j))
            edges.append((i, j, _metres(cost).hex()))
        # Preserve endpoint and edge order. Hex encodes the represented binary64
        # costs exactly; the manifest, frame and truth version are bound separately.
        projection = ('re-scoring-graph-v1', self.ground, self.aerial, edges,
                      reject_ground.hex(), reject_aerial.hex())
        raw = json.dumps(projection, ensure_ascii=True, separators=(',', ':')).encode('ascii')
        object.__setattr__(self, 'graph_ref', 'sha256:' + sha256(raw).hexdigest())


@dataclass(frozen=True, slots=True)
class PublishedMatching:
    plan_ref: str
    frame_ref: str
    graph_ref: str
    arm: Arm
    pairs: Matching


@dataclass(frozen=True, slots=True)
class CommonReference:
    """Reference and independently prepared claims supplied after publication."""

    payload: Mapping
    evidence: Mapping[str, EndpointClaim]
    complete_truth: CompleteTruthClaim | None


@dataclass(frozen=True, slots=True)
class PairCounts:
    tp: int
    fp: int
    fn: int

    @property
    def f1(self) -> float | None:
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else None


@dataclass(frozen=True, slots=True)
class SlotScore:
    status: Status
    counts: PairCounts | None = None


@dataclass(frozen=True, slots=True)
class FrameScore:
    binding: ReferenceBinding
    baseline: SlotScore
    relation: SlotScore
    gt_total: int | None
    unknown_endpoints: frozenset[tuple[Side, str]] | None

    @property
    def frame_ref(self) -> str:
        return self.binding.frame_ref


@dataclass(frozen=True, slots=True)
class PlanScore:
    plan_ref: str
    frames: tuple[FrameScore, ...]
    baseline_total: PairCounts | None
    relation_total: PairCounts | None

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


def _check_matching(pairs: Matching, legal: set[tuple[int, int]]) -> None:
    if type(pairs) is not tuple:
        raise ValueError('published pairs must be frozen as a tuple')
    ground, aerial = set(), set()
    for pair in pairs:
        if type(pair) is not tuple or len(pair) != 2 or any(type(k) is not int for k in pair):
            raise ValueError('published pairs must contain integer indices')
        i, j = pair
        if pair not in legal or i in ground or j in aerial:
            raise ValueError('published output must be a legal one-to-one matching')
        ground.add(i)
        aerial.add(j)


def _checked_publications(plan_ref, frames, publications):
    indexed: dict[str, dict[Arm, Matching]] = {}
    for record in publications:
        if (not isinstance(record, PublishedMatching) or record.plan_ref != plan_ref
                or not _identifier(record.frame_ref) or record.frame_ref not in frames
                or record.arm not in ('baseline', 'relation')):
            raise ValueError('publication must belong to a planned frame and arm')
        frame = frames[record.frame_ref]
        if record.graph_ref != frame.graph_ref:
            raise ValueError('publication does not match the frozen graph')
        slots = indexed.setdefault(record.frame_ref, {})
        if record.arm in slots:
            raise ValueError('duplicate publication for a planned slot')
        slots[record.arm] = record.pairs
    for frame_ref, slots in indexed.items():
        legal = {(i, j) for i, j, _ in frames[frame_ref].legal_edges}
        for pairs in slots.values():
            _check_matching(pairs, legal)
    return indexed


def _score_slot(frame, pairs, view: EdgeTruthView | None, unavailable: Status) -> SlotScore:
    if pairs is None:
        return SlotScore('not_published')
    if view is None:
        return SlotScore(unavailable)
    if not view.endpoints_certified or view.gt_total is None:
        return SlotScore('reference_unqualified')
    tp = sum(view.edge_truth[frame.ground[i], frame.aerial[j]] is True for i, j in pairs)
    return SlotScore('scored', PairCounts(tp, len(pairs) - tp, view.gt_total - tp))


def _score_frame(plan_ref, frame, outputs, references) -> FrameScore:
    binding = ReferenceBinding(plan_ref, frame.frame_ref, frame.graph_ref, frame.truth_evidence_ref)
    base, rel = outputs.get('baseline'), outputs.get('relation')
    common = references.get(frame.frame_ref) if outputs else None
    view, unavailable = None, 'reference_missing'
    if common is not None:
        try:
            if (not isinstance(common, CommonReference) or not isinstance(common.evidence, Mapping)
                    or (common.complete_truth is not None
                        and not isinstance(common.complete_truth, CompleteTruthClaim))):
                raise ValueError('invalid common reference')
            view = derive_edge_truth(
                binding=binding, ground=frame.ground, aerial=frame.aerial,
                legal_edges=tuple((frame.ground[i], frame.aerial[j]) for i, j, _ in frame.legal_edges),
                reference=common.payload, endpoint_evidence=common.evidence,
                complete_truth=common.complete_truth,
            )
        except ValueError:
            # Invalid evidence does not erase this slot, or any other frame's score.
            unavailable = 'reference_invalid'
    return FrameScore(binding, _score_slot(frame, base, view, unavailable),
                      _score_slot(frame, rel, view, unavailable),
                      None if view is None else view.gt_total,
                      None if view is None else view.unknown_endpoints)


def _total(slots: Iterable[SlotScore]) -> PairCounts | None:
    tp = fp = fn = 0
    for slot in slots:
        if slot.counts is None:
            return None
        tp += slot.counts.tp
        fp += slot.counts.fp
        fn += slot.counts.fn
    return PairCounts(tp, fp, fn)


def score_plan(*, plan_ref: str, frames: Iterable[PlannedFrame],
               publications: Iterable[PublishedMatching],
               references: Mapping[str, CommonReference]) -> PlanScore:
    """Score both arms against each frame's one common reference, in plan order.

    Invalid plans or publications are rejected before resolving evidence. An
    absent publication is not an empty matching. Missing, invalid, or unqualified
    references leave the published slots unscored; no complete arm total is
    returned unless every planned slot for that arm was scored.
    """
    if not _identifier(plan_ref) or not isinstance(references, Mapping):
        raise ValueError('expected a plan identifier and references by frame')
    by_frame: dict[str, PlannedFrame] = {}
    for frame in frames:
        if not isinstance(frame, PlannedFrame) or frame.frame_ref in by_frame:
            raise ValueError('a plan must contain distinct frozen frames')
        by_frame[frame.frame_ref] = frame
    if not by_frame:
        raise ValueError('a plan must not be empty')
    outputs = _checked_publications(plan_ref, by_frame, publications)
    rows = tuple(_score_frame(plan_ref, frame, outputs.get(frame.frame_ref, {}), references)
                 for frame in by_frame.values())
    return PlanScore(plan_ref, rows, _total(row.baseline for row in rows), _total(row.relation for row in rows))
