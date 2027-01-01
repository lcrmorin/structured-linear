"""Exact support repair for the joint Ward partition."""

from math import ceil

import numpy as np

from ._conditional import _ward

_MAX_STATES = 1_000_000


def _assignment(signatures, counts, events, groups, allowed, minimum, min_events):
    """Minimize moved training rows, then weighted within-group dispersion.

    Each assignment keeps a category intact. Searching labelled assignments
    also optimizes the alignment of the new groups to the original groups.
    Visit the original label first and prune by remaining support and the
    best known movement. Fail explicitly if the search cannot be certified.
    """
    k, n = len(groups), len(counts)
    original = [0] * n
    for g, cluster in enumerate(groups):
        for i in cluster:
            original[i] = g
    blocked = [0] * n
    if allowed is not None:
        for i in range(n):
            blocked[i] = sum(1 << int(j) for j in np.flatnonzero(~allowed[i]))
    order = sorted(range(n), key=lambda i: (-blocked[i].bit_count(), -counts[i], i))
    rows = list(map(int, counts))
    hits = list(map(int, events))
    # At any depth, the same suffix of categories remains to be allocated.
    remaining = np.cumsum([rows[i] for i in reversed(order)])[::-1]
    positives = np.cumsum([hits[i] for i in reversed(order)])[::-1]

    def branches(depth, moved, sizes, sums, masks):
        # Generate one sibling at a time. With many groups, eagerly stacking
        # every possible assignment would keep k copies per level.
        i = order[depth]
        for offset in range(k):
            g = (original[i] + offset) % k
            if blocked[i] & masks[g]:
                continue
            cost = moved + (rows[i] if offset else 0)
            if best is not None and cost > best[0]:
                continue
            yield (
                cost,
                sizes[:g] + (sizes[g] + rows[i],) + sizes[g + 1 :],
                sums[:g] + (sums[g] + hits[i],) + sums[g + 1 :],
                masks[:g] + (masks[g] | (1 << i),) + masks[g + 1 :],
            )

    empty = (0,) * k
    stack = [iter([(0, empty, empty, empty)])]
    best = None
    visited = 0
    while stack:
        state = next(stack[-1], None)
        if state is None:
            stack.pop()
            continue
        moved, sizes, sums, masks = state
        depth = len(stack) - 1
        visited += 1
        if visited > _MAX_STATES:
            raise RuntimeError(
                "JointGroups support search exceeded its limit of "
                f"{_MAX_STATES:,} states. Reduce the number of categories "
                "or relax the support requirements."
            )
        if best is not None and moved > best[0]:
            continue
        if depth == n:
            if min(sizes) < minimum or min(sums) < min_events:
                continue
            partition = tuple(
                tuple(i for i in range(n) if mask & (1 << i)) for mask in masks
            )
            loss = 0.0
            for group in partition:
                x = signatures[list(group)]
                w = counts[list(group)]
                center = np.average(x, axis=0, weights=w)
                loss += float(w @ np.sum((x - center) ** 2, axis=1))
            candidate = (moved, loss, partition)
            if best is None or candidate < best:
                best = candidate
            continue
        if sum(max(0, minimum - s) for s in sizes) > remaining[depth]:
            continue
        if sum(max(0, min_events - s) for s in sums) > positives[depth]:
            continue
        # Every under-supported group needs another whole category.
        if sum(r < minimum or e < min_events for r, e in zip(sizes, sums)) > n - depth:
            continue
        stack.append(branches(depth, moved, sizes, sums, masks))
    if best is None:
        raise ValueError(
            "No partition satisfies the minimum group support and max_difference "
            "constraints. Categories cannot be split."
        )
    return best[0], list(best[2])


def enforce_support(config, signatures, counts, records, groups, merges, allowed, task):
    """Apply support limits at the Ward cut, keeping all original pair limits."""
    n = int(counts.sum())
    minimum = int(config.min_group_size or 1)
    if config.min_group_fraction is not None:
        fraction = config.min_group_fraction
        size = ceil(n * float(fraction))
        # Decimal thresholds such as 0.14 can round upward when multiplied.
        if (size - 1) / n >= fraction:
            size -= 1
        minimum = max(minimum, size)
    min_events = int(config.min_group_events or 0)
    binary = task == "classification"
    if min_events and not binary:
        raise ValueError("min_group_events requires binary classification.")
    events = (
        np.array([r["events"] for r in records], dtype=int)
        if binary
        else np.zeros_like(counts)
    )
    if len(groups) * minimum > n or len(groups) * min_events > events.sum():
        raise ValueError(
            "Insufficient training rows or events for the minimum group support "
            "(min_group_size, min_group_fraction, min_group_events)."
        )

    def support(values):
        return [int(values[list(g)].sum()) for g in groups]

    moved = 0
    if min(support(counts)) < minimum or min(support(events)) < min_events:
        moved, groups = _assignment(
            signatures, counts, events, groups, allowed, minimum, min_events
        )
        # Rebuild an actual Ward tree inside each final group. The original
        # merges and variable contributions no longer describe the fitted map.
        owner = np.empty(len(counts), dtype=int)
        for g, cluster in enumerate(groups):
            owner[list(cluster)] = g
        _, merges = _ward(
            signatures, counts, len(groups), allowed=np.equal.outer(owner, owner)
        )
    return (
        groups,
        merges,
        {
            "min_group_size": minimum,
            "min_group_events": min_events or None,
            "counts": support(counts),
            "events": support(events) if binary else None,
            "moved": moved,
        },
    )
