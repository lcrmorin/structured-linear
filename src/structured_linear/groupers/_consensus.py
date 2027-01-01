"""Combine complete category partitions without comparing numeric group IDs."""

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass
from numbers import Integral, Real

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from ._report import grouping_result
from ._validation import validate_group_count, validate_positive_integer


@dataclass(frozen=True)
class ConsensusGroups:
    """Learn a consensus partition for one Pliable slope block.

    Use as a value in `slope_groups`. Within one training fold, bootstrap
    rows with replacement separately in each category, preserving counts.
    Refit the multivariate pilots on every draw with the fold's spline
    bases held fixed. A draw missing an entire response class is redrawn.
    Each single-class category uses the pooled pilot for that draw.

    Cluster the fraction of draws in which each pair is separated by
    average linkage, cutting at exactly n_groups. Blocks with identical
    n_resamples and random_state reuse draws and pilots. The final Pliable
    equation uses the original training rows. As for an integer count,
    n_groups=1 simply shares that effect without estimating a partition.

    Parameters
    ----------
    n_groups : int
        Number of groups in the pilot partitions and the final map.
    n_resamples : int, default=20
        Number of bootstrap partitions, at least two.
    random_state : nonnegative int or None, default=None
        Set a seed to reproduce the maps on the same ordered training data.
    """

    n_groups: int
    _: KW_ONLY
    n_resamples: int = 20
    random_state: int | None = None

    def __post_init__(self):
        validate_positive_integer(self.n_groups, "n_groups")
        validate_positive_integer(self.n_resamples, "n_resamples")
        if self.n_resamples < 2:
            raise ValueError("n_resamples must be at least two.")
        seed = self.random_state
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None.")


def _combine(labels, draws, n_groups, *, counts=(), **details):
    """Average-linkage consensus in the same category order as every draw."""
    n = len(labels)
    together = np.zeros((n, n), dtype=np.int64)
    for codes in draws:
        together += np.equal.outer(codes, codes)
    frequencies = together / len(draws)

    groups = {i: (i,) for i in range(n)}
    merges = []
    if n_groups < n:
        tree = linkage(squareform(1.0 - frequencies), method="average")
        # Cut by merge count so tied distances cannot remove extra groups.
        for i, (left, right, cost, _) in enumerate(tree[: n - n_groups]):
            a, b = groups.pop(int(left)), groups.pop(int(right))
            groups[n + i] = tuple(sorted(a + b))
            merges.append((a, b, cost))

    mapping, report = grouping_result(
        labels,
        counts,
        sorted(groups.values()),
        merges,
        selection="consensus",
        requested_group_count=int(n_groups),
        stop_reason="requested_group_count",
        cost_metric="average_disagreement",
        categories=list(labels),
        n_resamples=len(draws),
        co_membership=frequencies.tolist(),
        co_membership_counts=together.tolist(),
        **details,
    )
    final = [mapping[c] for c in labels]
    report["mean_ari"] = float(
        np.mean([adjusted_rand_score(final, codes) for codes in draws])
    )
    return mapping, report


def _valid_label(value):
    return isinstance(value, (str, Integral)) or (
        isinstance(value, Real) and np.isfinite(value)
    )


def consensus_map(maps, *, n_groups, return_report=False):
    """Combine two or more complete category maps into one fixed partition.

    Supply an iterable of mappings learned on training data with exactly
    the same categories. Category names and group labels must be strings or
    finite numbers. Group labels need only be consistent within a map.
    Each map gets one vote. Merge the pair of clusters with the lowest
    average fraction of votes separating their members until n_groups remain.
    Input category order and renumbering of the partitions have no effect.

    Return a dict suitable for FixedGrouper. Set return_report=True for a
    (mapping, report) tuple. The report lists categories in matrix order,
    co_membership probabilities, co_membership_counts, merge costs and the
    mean adjusted Rand index between the consensus and its input maps.
    No observation counts can be inferred from standalone maps.
    """
    labels = None
    draws = []
    for mapping in maps:
        if not isinstance(mapping, Mapping) or not mapping:
            raise ValueError("Each partition must be a nonempty category map.")
        if not all(_valid_label(v) for v in mapping):
            raise ValueError("Category labels must be strings or finite numbers.")
        if labels is None:
            labels = sorted(mapping, key=lambda x: (isinstance(x, str), x))
            validate_group_count(n_groups, len(labels))
        elif mapping.keys() != set(labels):
            raise ValueError("All maps must contain the same categories.")
        codes = {}
        draw = []
        for label in labels:
            group = mapping[label]
            if not _valid_label(group):
                raise ValueError("Group labels must be strings or finite numbers.")
            draw.append(codes.setdefault(group, len(codes)))
        draws.append(np.asarray(draw))
    if len(draws) < 2:
        raise ValueError("Supply at least two category maps.")
    mapping, report = _combine(labels, draws, n_groups)
    return (mapping, report) if return_report else mapping
