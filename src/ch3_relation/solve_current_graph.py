"""R-E current-only partial assignment on the frozen prediction graph.

All assignments use SciPy's float64 linear_sum_assignment. Cardinality and
index order break ties in the original objective, without perturbing it or
using the near-optimal tolerance as a tie tolerance. This is not an exact
arithmetic certificate, a near-optimal enumerator, or a scene runner.
"""
from dataclasses import dataclass
from itertools import chain
from math import fsum, isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True, slots=True)
class Baseline:
    pairs: tuple[tuple[int, int], ...]
    benefit_m: float


def _distance(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError('costs must be finite nonnegative metre values')
    return float(value)


def _positive_benefits(n_ground, n_aerial, legal_edges, reject_ground_m, reject_aerial_m):
    if any(type(n) is not int or n < 0 for n in (n_ground, n_aerial)):
        raise ValueError('endpoint counts must be nonnegative integers')
    reject_both = _distance(reject_ground_m) + _distance(reject_aerial_m)
    if not isfinite(reject_both):
        raise ValueError('sum of rejection costs must be finite')
    benefits, seen = {}, set()
    for edge in legal_edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise ValueError('expected each legal edge as [ground index, aerial index, cost_m]')
        i, j, cost = edge
        if type(i) is not int or type(j) is not int or not (0 <= i < n_ground and 0 <= j < n_aerial):
            raise ValueError('legal edge endpoint outside the frozen graph')
        if (i, j) in seen:
            raise ValueError('duplicate legal edge')
        seen.add((i, j))
        saved = reject_both - _distance(cost)
        # A negative edge can be dropped to improve the primary objective;
        # a zero edge can be dropped to improve cardinality at the same value.
        # This working mask is for the baseline ONLY, never near-optimal search.
        if saved > 0:
            benefits[i, j] = saved
    return benefits


def _real_pairs(matrix, rows, cols):
    left, right = linear_sum_assignment(matrix)
    return tuple((rows[i], cols[j]) for i, j in zip(left, right) if i < len(rows) and j < len(cols))


def _exact_size(cost, rows, cols, k):
    if k == 0:
        return ()
    m, n = len(rows), len(cols)
    if k > min(m, n):
        return None
    # m-k dummy columns must use real rows, n-k dummy rows must use real
    # columns. No dummy-to-dummy edges: precisely k real pairs must remain.
    augmented = np.full((m + n - k, m + n - k), np.inf, dtype=np.float64)
    augmented[:m, :n] = cost[np.ix_(rows, cols)]
    augmented[:m, n:] = 0.
    augmented[m:, :n] = 0.
    try:
        return _real_pairs(augmented, rows, cols)
    except ValueError as exc:
        if exc.args != ('cost matrix is infeasible',):
            raise
        return None


def solve_baseline(*, n_ground, n_aerial, legal_edges, reject_ground_m, reject_aerial_m):
    """Return the primary optimum, then fewest pairs, then smallest edge tuple.

    Pass counts from the two frozen endpoint arrays, that frame's legal_edges
    and the two configured reject costs. The input edges are not modified.
    Comparisons use the unperturbed float64 benefits and their signed sum;
    any constrained solve beating the primary result fails closed.
    """
    b = _positive_benefits(n_ground, n_aerial, legal_edges, reject_ground_m, reject_aerial_m)
    if not b:
        return Baseline((), 0.)
    ground, aerial = range(n_ground), range(n_aerial)
    cost = np.full((n_ground, n_aerial), np.inf, dtype=np.float64)
    for (i, j), benefit in b.items():
        cost[i, j] = -benefit
    root_cost = np.zeros((n_ground, n_aerial + n_ground), dtype=np.float64)
    root_cost[:, :n_aerial] = cost  # free dummy columns allow every ground vertex to reject
    primary = _real_pairs(root_cost, ground, aerial)
    if not primary:
        raise ArithmeticError('primary solve returned no pair despite positive benefits')
    primary_neg = tuple(-b[p] for p in primary)
    primary_value = -fsum(primary_neg)

    def keeps_primary(pairs):
        change = fsum(chain((b[p] for p in pairs), primary_neg))
        if change > 0:
            raise ArithmeticError('constrained assignment beats the primary optimum')
        return change == 0.

    witness = primary
    for k in range(1, len(primary)):
        candidate = _exact_size(cost, ground, aerial, k)
        if candidate is not None and keeps_primary(candidate):
            witness = candidate
            break

    # Choose the earliest next pair that still has a k-pair completion with
    # the same primary objective. The saved witness avoids one solve per step.
    size = len(witness)
    chosen, used = [], set()
    for edge in sorted(b):
        i, j = edge
        if j in used or (chosen and i <= chosen[-1][0]):
            continue
        pos = len(chosen)
        if edge != witness[pos]:
            free_cols = tuple(a for a in aerial if a not in used and a != j)
            tail = _exact_size(cost, range(i + 1, n_ground), free_cols, size - pos - 1)
            if tail is None:
                continue
            candidate = (*chosen, edge, *tail)
            if not keeps_primary(candidate):
                continue
            witness = candidate
        chosen.append(edge)
        used.add(j)
        if len(chosen) == size:
            return Baseline(tuple(chosen), primary_value)
    raise ArithmeticError('no completion for a previously feasible optimal assignment')
