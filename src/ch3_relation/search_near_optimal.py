"""Bounded R-E candidate search and independent replay of terminal prefixes.

This is a single-frame, in-memory component. It uses the same binary64 edge
savings as solve_baseline, but never reads the solver's rounded objective,
filters legal edges by benefit, or uses relation or evaluation inputs.
"""
from dataclasses import dataclass
from itertools import chain
from math import fsum, isfinite


Matching = tuple[tuple[int, int], ...]
Prefix = tuple[int | None, ...]


@dataclass(frozen=True, slots=True)
class NearOptimalResult:
    status: str
    nodes_visited: int
    observed_at_anchor: int
    candidates: tuple[Matching, ...] = ()
    cover: tuple[Prefix, ...] = ()

    @property
    def candidate_count(self) -> int | None:
        return len(self.candidates) if self.status == 'complete' else None


def _nonnegative(value, name):
    if type(value) not in (int, float) or value < 0:
        raise ValueError(f'{name} must be a nonnegative finite metre value')
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} is outside float64 range') from exc
    if not isfinite(value):
        raise ValueError(f'{name} must be a nonnegative finite metre value')
    return value


def _prepare(n_ground, n_aerial, legal_edges, reject_ground_m, reject_aerial_m,
             baseline_pairs, epsilon_m):
    if any(type(n) is not int or n < 0 for n in (n_ground, n_aerial)):
        raise ValueError('endpoint counts must be nonnegative integers')
    epsilon = _nonnegative(epsilon_m, 'epsilon')
    rejection = _nonnegative(reject_ground_m, 'ground rejection') + _nonnegative(
        reject_aerial_m, 'aerial rejection')
    if not isfinite(rejection):
        raise ValueError('sum of rejection costs must be finite')
    rows = tuple({} for _ in range(n_ground))
    for edge in legal_edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise ValueError('expected a legal edge with two indices and a cost')
        i, j, cost = edge
        if type(i) is not int or type(j) is not int or not (0 <= i < n_ground and 0 <= j < n_aerial):
            raise ValueError('legal edge endpoint outside the frozen graph')
        if j in rows[i]:
            raise ValueError('duplicate legal edge')
        rows[i][j] = rejection - _nonnegative(cost, 'edge cost')

    if type(baseline_pairs) is not tuple:
        raise ValueError('baseline must be an ordered tuple of legal pairs')
    used, negative_baseline = set(), []
    previous = -1
    for pair in baseline_pairs:
        if type(pair) is not tuple or len(pair) != 2 or any(type(k) is not int for k in pair):
            raise ValueError('baseline edges must be integer pairs')
        i, j = pair
        if i <= previous or i >= n_ground or j not in rows[i] or j in used:
            raise ValueError('baseline must be a feasible matching in strict row order')
        used.add(j)
        previous = i
        negative_baseline.append(-rows[i][j])
    return rows, tuple(negative_baseline), epsilon


def _replay(rows, baseline, negative_baseline, epsilon, cover):
    if type(cover) is not tuple or not cover:
        raise ValueError('cover must be a nonempty tuple of terminal prefixes')
    terminal, trie = object(), {}
    for prefix in cover:
        if (type(prefix) is not tuple or len(prefix) > len(rows)
                or any(j is not None and type(j) is not int for j in prefix)):
            raise ValueError('invalid cover prefix')
        node = trie
        for j in prefix:
            if terminal in node:
                raise ValueError('overlapping cover prefixes')
            node = node.setdefault(j, {})
        if node:
            raise ValueError('duplicate or overlapping cover prefixes')
        node[terminal] = True

    candidates, pending = [], [(trie, 0, (), frozenset())]
    while pending:
        node, i, pairs, used = pending.pop()
        if terminal not in node:
            if i == len(rows) or node.keys() != ({None} | (rows[i].keys() - used)):
                raise ValueError('cover omits or invents a feasible branch')
            for j, child in node.items():
                if j is None:
                    pending.append((child, i + 1, pairs, used))
                else:
                    pending.append((child, i + 1, (*pairs, (i, j)), used | {j}))
            continue

        terms = tuple(rows[g][a] for g, a in pairs)
        if i < len(rows):
            # Recompute each remaining row's best possible contribution. No
            # producer bound, candidate list, or completion flag is accepted.
            maxima = [0.] * (len(rows) - i)
            for r in range(i, len(rows)):
                for j, value in rows[r].items():
                    if j not in used and value > maxima[r - i]:
                        maxima[r - i] = value
            if fsum(chain(terms, maxima, negative_baseline, (epsilon,))) >= 0.:
                raise ValueError('unexpanded prefix not strictly below the candidate threshold')
        else:
            delta = fsum(chain(terms, negative_baseline))
            if delta > 0. or (delta == 0. and (len(pairs), pairs) < (len(baseline), baseline)):
                raise ValueError('covered leaf defeats the supplied canonical baseline')
            if fsum(chain(terms, negative_baseline, (epsilon,))) >= 0.:
                candidates.append(pairs)
    if baseline not in candidates:
        raise ValueError('cover did not recover the supplied baseline')
    return tuple(sorted(candidates))


def verify_near_optimal_cover(*, n_ground, n_aerial, legal_edges, reject_ground_m,
                              reject_aerial_m, baseline_pairs, epsilon_m, cover):
    """Recover the entire candidate set from a valid cover, or raise.

    A prefix gives consecutive ground-row choices (None for rejected); each
    terminal shorter than n_ground represents a strictly excluded subtree.
    Only the supplied float64 graph is certified, not physical geometry or GT.
    """
    rows, negative_baseline, epsilon = _prepare(
        n_ground, n_aerial, legal_edges, reject_ground_m, reject_aerial_m, baseline_pairs, epsilon_m)
    return _replay(rows, baseline_pairs, negative_baseline, epsilon, cover)


def _children(row, prefix, used, terms):
    yield (*prefix, None), used, terms
    for j in sorted(row):
        if j not in used:
            yield (*prefix, j), used | {j}, (*terms, row[j])


def search_near_optimal(*, n_ground, n_aerial, legal_edges, reject_ground_m, reject_aerial_m,
                        baseline_pairs, epsilon_m, max_candidates, max_nodes) -> NearOptimalResult:
    """Search using 179's pairs and the original legal graph. Both limits are explicit.

    Only 'complete' exposes independently replayed candidates and a checked
    canonical anchor. For any other status, observed_at_anchor is only a lower
    bound relative to the supplied anchor, not a certified near-optimal count;
    no ranking prefix or exact fallback is exported. Invalid input or numeric
    overflow raises. The node limit bounds DFS visits, not time or total cost.
    """
    if any(type(n) is not int or n < 1 for n in (max_candidates, max_nodes)):
        raise ValueError('candidate and node limits must be positive integers')
    rows, negative_baseline, epsilon = _prepare(
        n_ground, n_aerial, legal_edges, reject_ground_m, reject_aerial_m, baseline_pairs, epsilon_m)
    stack = [iter((((), frozenset(), ()),))]
    cover, visited, found = [], 0, 0
    baseline_key = (len(baseline_pairs), baseline_pairs)
    while stack:
        entry = next(stack[-1], None)
        if entry is None:
            stack.pop()
            continue
        if visited == max_nodes:
            return NearOptimalResult('node_limit', visited, found)
        prefix, used, terms = entry
        visited += 1
        i = len(prefix)
        if i == n_ground:
            cover.append(prefix)
            # Compare signed terms in one fsum. Subtracting two rounded totals
            # would lose small strict gains or losses next to a large shared sum.
            delta = fsum(chain(terms, negative_baseline))
            if delta > 0.:
                return NearOptimalResult('baseline_suboptimal', visited, found)
            if delta == 0.:
                pairs = tuple((r, j) for r, j in enumerate(prefix) if j is not None)
                if (len(pairs), pairs) < baseline_key:
                    return NearOptimalResult('baseline_tie_mismatch', visited, found)
            if fsum(chain(terms, negative_baseline, (epsilon,))) >= 0.:
                found += 1
                if found > max_candidates:
                    return NearOptimalResult('capacity_exceeded', visited, found)
            continue

        relaxed = (max((v for j, v in row.items() if v > 0. and j not in used), default=0.)
                   for row in rows[i:])
        if fsum(chain(terms, relaxed, negative_baseline, (epsilon,))) < 0.:
            cover.append(prefix)
        else:
            stack.append(_children(rows[i], prefix, used, terms))

    terminal_cover = tuple(cover)
    candidates = _replay(rows, baseline_pairs, negative_baseline, epsilon, terminal_cover)
    if len(candidates) != found:
        raise ArithmeticError('cover replay disagrees with search candidate count')
    return NearOptimalResult('complete', visited, found, candidates, terminal_cover)
