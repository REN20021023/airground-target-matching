"""Apply the thesis R-E relation rule on one certified float64 current graph.

Distance tables describe same-side, canonical undirected endpoint pairs in
metres. The caller must qualify the physical geometry independently. This
component neither establishes that qualification nor publishes or scores an arm.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain, repeat
from math import fsum, isfinite

from .search_near_optimal import Matching, verify_near_optimal_cover


Pair = tuple[int, int]


@dataclass(frozen=True, slots=True)
class RelationDecision:
    status: str
    selected: Matching | None
    candidate_count: int | None
    support: tuple[Pair, ...] | None = None
    residuals: tuple[tuple[Matching, float], ...] | None = None
    gap: float | None = None


def _nonnegative_float(value, name):
    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(f'{name} is outside float64 range') from exc
        if isfinite(number) and number >= 0.:
            return number
    raise ValueError(f'{name} must be a finite nonnegative number')


def _distance_table(raw, size):
    if not isinstance(raw, Mapping):
        raise ValueError('distance table must map undirected endpoint pairs to metres or None')
    distances = {}
    for pair, value in raw.items():
        if (type(pair) is not tuple or len(pair) != 2 or any(type(i) is not int for i in pair)
                or not 0 <= pair[0] < pair[1] < size):
            raise ValueError('invalid or noncanonical distance pair')
        distances[pair] = None if value is None else _nonnegative_float(value, 'distance')
    return distances


def _air_pair(mapping, i, k):
    j, l = mapping[i], mapping[k]
    return (j, l) if j < l else (l, j)


def _term(ground, aerial, scale):
    difference = abs(ground - aerial)
    return 1. if difference >= scale else difference / scale


def _signed_difference(left, right, margin=0.):
    # All candidates have the same denominator. Compare signed term sums; a
    # margin is subtracted once per support pair without rounding n * margin.
    return fsum(chain(left, (-term for term in right), repeat(-margin, len(left)) if margin else ()))


def apply_relation_gate(*, n_ground, n_aerial, legal_edges, reject_ground_m, reject_aerial_m,
                        baseline_pairs, epsilon_m, cover, ground_distances, aerial_distances,
                        scale_m, q_min, margin, geometry_qualified=None) -> RelationDecision:
    """Recheck the cover on this graph, then apply common support and the strict gap.

    Pass search_near_optimal(...).cover, not its candidate list or status bit.
    An empty cover leaves selection undefined (including any exact fallback);
    a malformed/nonqualifying nonempty cover raises. None support means that
    support was not constructed; () is a computed empty support. Reported
    residuals are rounded means; ranking and the strict gap use signed sums
    of the represented clipped terms, not a difference of those means.
    """
    if geometry_qualified is not None and type(geometry_qualified) is not bool:
        raise ValueError('geometry qualification must be True, False or None')
    scale = _nonnegative_float(scale_m, 'scale_m')
    margin = _nonnegative_float(margin, 'margin')
    if scale == 0. or type(q_min) is not int or q_min < 1:
        raise ValueError('scale_m and integer q_min must both be positive')
    if type(cover) is tuple and not cover:
        return RelationDecision('candidate_unverified', None, None)

    candidates = verify_near_optimal_cover(
        n_ground=n_ground, n_aerial=n_aerial, legal_edges=legal_edges,
        reject_ground_m=reject_ground_m, reject_aerial_m=reject_aerial_m,
        baseline_pairs=baseline_pairs, epsilon_m=epsilon_m, cover=cover)
    count = len(candidates)
    if count == 1:
        return RelationDecision('single_candidate', baseline_pairs, count)
    if geometry_qualified is not True:
        return RelationDecision('geometry_unqualified', baseline_pairs, count)

    ground = _distance_table(ground_distances, n_ground)
    aerial = _distance_table(aerial_distances, n_aerial)
    maps = tuple(dict(matching) for matching in candidates)
    common = set(maps[0]).intersection(*maps[1:])
    support = tuple((i, k) for i, k in sorted(ground)
                    if i in common and k in common and ground[i, k] is not None
                    and all(aerial.get(_air_pair(mapping, i, k)) is not None for mapping in maps))
    size = len(support)
    if size < q_min:
        return RelationDecision('insufficient_common_support', baseline_pairs, count, support)

    residuals = []
    best = runner_up = None
    for matching, mapping in zip(candidates, maps):
        terms = tuple(_term(ground[i, k], aerial[_air_pair(mapping, i, k)], scale) for i, k in support)
        residuals.append((matching, fsum(terms) / size))
        if best is None or _signed_difference(terms, best[1]) < 0.:
            runner_up, best = best, (matching, terms)
        elif runner_up is None or _signed_difference(terms, runner_up[1]) < 0.:
            runner_up = (matching, terms)

    gap_sum = _signed_difference(runner_up[1], best[1])
    gap = gap_sum / size
    if gap == 0. and gap_sum != 0.:
        raise ArithmeticError('a positive relation gap is below float64 output range')
    # A gap between means of clipped terms can never strictly exceed one.
    if margin >= 1. or _signed_difference(runner_up[1], best[1], margin) <= 0.:
        status, selected = 'relation_not_separated', baseline_pairs
    else:
        selected = best[0]
        status = 'relation_confirmed' if selected == baseline_pairs else 'relation_selected'
    return RelationDecision(status, selected, count, support, tuple(residuals), gap)
