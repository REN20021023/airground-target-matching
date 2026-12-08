"""Same-side endpoint links for evaluation only; no source I/O or scene runner.

The caller supplies the frozen endpoint order, a coverage-qualified inventory
(or unknown), and both box projections in the same declared metric BEV plane
and class vocabulary. Inventory/projection membership is checked here; neither
the evidence's origin nor the coordinate/class projection is certified here.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from math import cos, fsum, isfinite, sin

import numpy as np
from scipy.optimize import linear_sum_assignment

from .annotation_inventory import AnnotationRow, FrameInventory
from .solve_current_graph import _exact_size  # Only the shared float64 cardinality construction.


def _identifier(value):
    return type(value) is str and bool(value.strip())


def _number(value):
    if type(value) not in (int, float):
        raise ValueError('expected a finite float64 value')
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError('number outside the float64 range') from exc
    if not isfinite(value):
        raise ValueError('expected a finite float64 value')
    return value


@dataclass(frozen=True, slots=True)
class BevBox:
    """Centre and local-axis lengths in metres, positive yaw CCW in radians."""
    label: str
    x_m: float
    y_m: float
    size_x_m: float
    size_y_m: float
    yaw_rad: float

    def __post_init__(self):
        if not _identifier(self.label):
            raise ValueError('each projected box needs a mapped class')
        for name in ('x_m', 'y_m', 'size_x_m', 'size_y_m', 'yaw_rad'):
            object.__setattr__(self, name, _number(getattr(self, name)))
        if (min(self.size_x_m, self.size_y_m) / 2. <= 0.
                or not 0. < self.size_x_m * self.size_y_m < float('inf')):
            raise ValueError('box needs positive lengths and representable area')


@dataclass(frozen=True, slots=True)
class EndpointLink:
    endpoint_id: str
    annotation_token: str | None  # None means no link under the supplied, complete inputs.
    instance_token: str | None
    iou: float | None


def _corners(box, x, y):
    hx, hy = box.size_x_m / 2., box.size_y_m / 2.
    c, s = cos(box.yaw_rad), sin(box.yaw_rad)
    return [(x + (c*u - s*v), y + (s*u + c*v))
            for u, v in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def _area(poly):
    if len(poly) < 3:
        return 0.
    x, y = poly[0]
    return .5 * fsum((u - x)*(q - y) - (v - y)*(p - x)
                     for (u, v), (p, q) in zip(poly[1:-1], poly[2:]))


def _clip(subject, clip):
    """Clip against the four CCW half planes of the second rectangle."""
    for (x, y), (u, v) in zip(clip, clip[1:] + clip[:1]):
        if not subject:
            break

        def distance(point):
            value = (u - x)*(point[1] - y) - (v - y)*(point[0] - x)
            if not isfinite(value):
                raise ArithmeticError('unrepresentable rectangle half-plane test')
            return value

        prev = subject[-1]
        dprev = distance(prev)
        kept = []
        for point in subject:
            d = distance(point)
            if (d >= 0.) != (dprev >= 0.):
                den = dprev - d
                if not isfinite(den):
                    raise ArithmeticError('unrepresentable rectangle intersection')
                t = dprev / den
                kept.append(((1.-t)*prev[0] + t*point[0], (1.-t)*prev[1] + t*point[1]))
            if d >= 0.:
                kept.append(point)
            prev, dprev = point, d
        subject = kept
    return subject


def _oriented_iou(a, b):
    # Subtract the common origin before constructing corners.
    p = _corners(a, 0., 0.)
    q = _corners(b, b.x_m - a.x_m, b.y_m - a.y_m)
    if not all(isfinite(value) for xy in chain(p, q) for value in xy):
        raise ArithmeticError('unrepresentable relative rectangle coordinates')
    if any(max(xs) <= min(ys) or max(ys) <= min(xs)
           for xs, ys in zip(zip(*p), zip(*q))):
        return 0.
    area_p, area_q = _area(p), _area(q)
    if min(area_p, area_q) <= 0. or not all(map(isfinite, (area_p, area_q))):
        raise ArithmeticError('degenerate or unrepresentable oriented rectangle')
    area_inter = _area(_clip(p, q))
    if not isfinite(area_inter):
        raise ArithmeticError('unrepresentable intersection area')
    inter = min(area_p, area_q, max(area_inter, 0.))
    return inter / fsum((area_p, -inter, area_q))


def _optimal_pairs(n, m, ious):
    if not ious:
        return ()
    # First solve only for count: legal real edges cost -1; rejecting costs 0.
    count_cost = np.zeros((n, m + n), dtype=np.float64)
    count_cost[:, :m] = np.inf
    cost = np.full((n, m), np.inf, dtype=np.float64)
    for (i, j), iou in ious.items():
        count_cost[i, j] = -1.
        cost[i, j] = -iou
    _, cols = linear_sum_assignment(count_cost)
    k = int(np.count_nonzero(cols < m))
    del count_cost

    # Then fix k and minimize negative IoU, without mixing weights with count.
    rows, cols = range(n), range(m)
    witness = _exact_size(cost, rows, cols, k)
    if not k or witness is None:
        raise ArithmeticError('no completion at the maximum link count')
    optimum_neg = tuple(-ious[pair] for pair in witness)
    chosen, used = [], set()
    for i, j in sorted(ious):
        if j in used or (chosen and i <= chosen[-1][0]):
            continue
        edge = i, j
        if edge != witness[len(chosen)]:
            tail = _exact_size(cost, range(i+1, n), tuple(c for c in cols if c not in used and c != j),
                               k - len(chosen) - 1)
            if tail is None:
                continue
            candidate = (*chosen, edge, *tail)
            change = fsum(chain((ious[p] for p in candidate), optimum_neg))
            if change > 0.:
                raise ArithmeticError('constrained assignment beats the fixed-count IoU optimum')
            if change < 0.:
                continue
            witness = candidate
        chosen.append(edge)
        used.add(j)
        if len(chosen) == k:
            return tuple(chosen)
    raise ArithmeticError('no canonical completion at the best count and IoU')


def _ordered_boxes(boxes, ids):
    if not isinstance(boxes, Mapping) or set(boxes) != set(ids):
        raise ValueError('projection must have exactly the supplied inventory keys')
    ordered = tuple(boxes[key] for key in ids)
    if any(type(box) is not BevBox for box in ordered):
        raise ValueError('each inventory key requires a projected BEV box')
    return ordered


def link_side(*, endpoint_ids: tuple[str, ...], prediction_boxes: Mapping[str, BevBox],
              frame: FrameInventory, annotation_boxes: Mapping[str, BevBox] | None,
              min_iou: float) -> tuple[EndpointLink, ...] | None:
    """Gate same-class edges at IoU >= min_iou, then maximize count and IoU.

    A tie is the lexicographically first edge tuple by frozen prediction index
    and annotation token. Return one row per frozen endpoint, including rejects;
    return None for missing coverage, not a tuple of synthetic no-link rows.
    This is not a cross-side truth constructor or an exact arithmetic certificate.
    """
    threshold = _number(min_iou)
    if not 0. < threshold <= 1.:
        raise ValueError('expected an explicitly chosen IoU threshold in (0, 1]')
    if (type(endpoint_ids) is not tuple or not all(map(_identifier, endpoint_ids))
            or len(set(endpoint_ids)) != len(endpoint_ids)):
        raise ValueError('expected a frozen tuple of unique endpoint IDs')
    predicted = _ordered_boxes(prediction_boxes, endpoint_ids)
    if (type(frame) is not FrameInventory or not _identifier(frame.frame_ref)
            or type(frame.observed_count) is not int or frame.observed_count < 0):
        raise ValueError('expected a frame annotation inventory')
    rows = frame.annotations
    if rows is None:
        if frame.coverage_ref is not None or annotation_boxes is not None:
            raise ValueError('unqualified inventory cannot supply annotation projections')
        return None
    if (type(rows) is not tuple or len(rows) != frame.observed_count or not _identifier(frame.coverage_ref)
            or any(type(r) is not AnnotationRow or not _identifier(r.token) or not _identifier(r.instance_token)
                   for r in rows)
            or len({r.token for r in rows}) != len(rows) or len({r.instance_token for r in rows}) != len(rows)):
        raise ValueError('inconsistent coverage-qualified frame inventory')
    rows = sorted(rows, key=lambda row: row.token)
    annotated = _ordered_boxes(annotation_boxes, tuple(row.token for row in rows))
    eligible = {}
    for i, p in enumerate(predicted):
        for j, a in enumerate(annotated):
            if p.label == a.label:
                iou = _oriented_iou(p, a)
                if iou >= threshold:
                    eligible[i, j] = iou
    selected = dict(_optimal_pairs(len(predicted), len(annotated), eligible))
    result = []
    for i, endpoint in enumerate(endpoint_ids):
        j = selected.get(i)
        if j is None:
            result.append(EndpointLink(endpoint, None, None, None))
        else:
            result.append(EndpointLink(endpoint, rows[j].token, rows[j].instance_token, eligible[i, j]))
    return tuple(result)
