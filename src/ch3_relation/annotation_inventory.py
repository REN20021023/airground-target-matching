"""Stream a pinned annotation table for the evaluation side only.

A valid table and a matching digest do not prove annotation coverage. Only a
separately supplied, matching frame claim can qualify rows (including zero).
This reader checks that claim's binding and count, not its independent origin.
It derives neither links nor truth pairs and has no default data paths.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re

from tools.thesis_analysis.griffin_visibility_json_stream import JSONRecordStream

from .annotation_export_stream import GRIFFIN_EXPORT_LAYOUT, GriffinAnnotationArrayStream


@dataclass(frozen=True, slots=True)
class AnnotationLimits:
    max_bytes: int
    max_record_bytes: int
    max_records: int
    max_retained: int
    chunk_bytes: int = 65536
    layout: str = 'array'  # Select Griffin's known export layout explicitly, never by detection.


@dataclass(frozen=True, slots=True)
class CoverageClaim:
    plan_ref: str
    frame_ref: str
    side: str
    source_sha256: str
    annotation_count: int
    evidence_ref: str


@dataclass(frozen=True, slots=True)
class AnnotationRow:
    token: str
    instance_token: str
    category_token: str
    translation: tuple[float, ...]
    size: tuple[float, ...]
    rotation: tuple[float, ...]  # Source wxyz; finite/nonzero, not pose-certified.
    record_index: int  # Zero-based in the whole source, not the retained subset.
    record_sha256: str


@dataclass(frozen=True, slots=True)
class FrameInventory:
    frame_ref: str
    observed_count: int
    annotations: tuple[AnnotationRow, ...] | None  # None = not coverage-qualified.
    coverage_ref: str | None


@dataclass(frozen=True, slots=True)
class AnnotationInventory:
    plan_ref: str
    side: str
    source_sha256: str
    bytes_read: int
    rows_read: int
    frames: tuple[FrameInventory, ...]


def _identifier(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _vector(value, length):
    if (type(value) is not list or len(value) != length
            or any(type(v) not in (int, float) for v in value)):
        raise ValueError('invalid annotation box vector')
    try:
        values = tuple(map(float, value))
    except OverflowError as exc:
        raise ValueError('annotation box vector is outside the float64 range') from exc
    if not all(map(isfinite, values)):
        raise ValueError('nonfinite annotation box vector')
    return values


def _project(envelope):
    row = envelope['record']
    keys = tuple(row.get(key) for key in ('token', 'instance_token', 'category_token'))
    if not all(map(_identifier, keys)):
        raise ValueError('missing annotation, instance, or category token in a planned frame')
    translation = _vector(row.get('translation'), 3)
    size = _vector(row.get('size'), 3)
    rotation = _vector(row.get('rotation'), 4)
    if min(size) <= 0. or not any(rotation):
        raise ValueError('invalid annotation size or zero quaternion')
    return AnnotationRow(*keys, translation, size, rotation,
                         envelope['record_index'], envelope['raw_sha256'])


def read_annotation_inventory(*, path: Path, plan_ref: str, side: str, frame_refs: tuple[str, ...],
                              source_sha256: str, coverage: Mapping[str, CoverageClaim],
                              limits: AnnotationLimits) -> AnnotationInventory:
    """Return the original plan in order only after EOF, array closure and SHA.

    Staged rows are bounded; even unplanned rows count toward input limits and
    must parse and identify their sample. They do not enter the result. No rows
    from an unqualified frame are returned (only its observed row count).
    These are input limits, not process memory/time limits or authorization.
    """
    if (not _identifier(plan_ref) or side not in ('ground', 'aerial')
            or type(frame_refs) is not tuple or not frame_refs
            or not all(map(_identifier, frame_refs)) or len(set(frame_refs)) != len(frame_refs)):
        raise ValueError('expected one side and a nonempty ordered plan of unique frames')
    if type(source_sha256) is not str or re.fullmatch(r'[0-9a-f]{64}', source_sha256) is None:
        raise ValueError('expected a pinned annotation table SHA-256')
    if not isinstance(coverage, Mapping) or not coverage.keys() <= set(frame_refs):
        raise ValueError('coverage may only be supplied for a planned frame')
    claims = dict(coverage)
    for frame_ref, claim in claims.items():
        if (not isinstance(claim, CoverageClaim)
                or (claim.plan_ref, claim.frame_ref, claim.side, claim.source_sha256)
                != (plan_ref, frame_ref, side, source_sha256)
                or type(claim.annotation_count) is not int or claim.annotation_count < 0
                or not _identifier(claim.evidence_ref)):
            raise ValueError('coverage claim is invalid or bound to a different subject')
    if (not isinstance(limits, AnnotationLimits) or type(limits.chunk_bytes) is not int
            or not 1 <= limits.chunk_bytes <= 65536 or type(limits.max_retained) is not int
            or limits.max_retained < 0):
        raise ValueError('invalid annotation intake limits')
    if type(limits.layout) is not str or limits.layout not in ('array', GRIFFIN_EXPORT_LAYOUT):
        raise ValueError('unsupported annotation array layout')
    stream_limits = dict(max_bytes=limits.max_bytes, max_record_bytes=limits.max_record_bytes,
                         max_records=limits.max_records)
    stream = (GriffinAnnotationArrayStream(**stream_limits) if limits.layout == GRIFFIN_EXPORT_LAYOUT
              else JSONRecordStream(layout='array', **stream_limits))
    by_frame = {ref: {} for ref in frame_refs}
    selected_tokens = set()
    remaining = limits.max_bytes
    with path.open('rb', buffering=0) as src:
        # One byte past the accepted budget suffices to diagnose oversize.
        while chunk := src.read(min(limits.chunk_bytes, remaining + 1)):
            remaining -= len(chunk)
            for envelope in stream.feed(chunk):
                ref = envelope['record'].get('sample_token')
                if not _identifier(ref):
                    raise ValueError('cannot scope annotation without a sample token')
                if ref not in by_frame:
                    continue
                if len(selected_tokens) >= limits.max_retained:
                    raise ValueError('planned annotation retention limit exceeded')
                row = _project(envelope)
                group = by_frame[ref]
                if row.instance_token in group or row.token in selected_tokens:
                    raise ValueError('duplicate instance in a frame or duplicate planned annotation token')
                group[row.instance_token] = row
                selected_tokens.add(row.token)
    stream.finish()
    checked = stream.receipt()
    if checked['received_sha256'] != source_sha256:
        raise ValueError('annotation table SHA-256 does not match the supplied pin')

    frames = []
    for ref, group in by_frame.items():
        claim = claims.get(ref)
        count = len(group)
        if claim is not None and count != claim.annotation_count:
            raise ValueError('annotation rows disagree with the independent coverage count')
        frames.append(FrameInventory(ref, count, None if claim is None else tuple(group.values()),
                                     None if claim is None else claim.evidence_ref))
    return AnnotationInventory(plan_ref, side, source_sha256, checked['bytes_received'],
                               checked['records_parsed'], tuple(frames))
