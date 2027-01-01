"""One category partition for several effects, with optional distance limits."""

from dataclasses import KW_ONLY, dataclass
from math import isfinite
from numbers import Real

import numpy as np
from scipy.spatial.distance import cdist, pdist

from ._conditional import _signatures, _ward
from ._report import grouping_result
from ._support import enforce_support
from ._validation import validate_positive_integer


def _check_value(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must contain finite nonnegative numbers.")


@dataclass(frozen=True)
class JointGroups:
    """Learn a common category map for two or more Pliable predictors.

    Use as the value for a tuple key in slope_groups. Each predictor,
    including an entire spline basis, contributes one centered pilot
    effect on the training design. Normalize each effect by its total
    between-category dispersion, then apply count-weighted Ward merging.
    An effect with no between-category variation contributes zero cost.
    Absolute limits apply to the original effects before normalization.

    Parameters
    ----------
    n_groups : int
        Number of groups requested, at least two.
    weights : tuple of float or None, default=None
        Nonnegative weights in tuple-key order, normalized to sum to one.
        Default is equal weights. A zero weight leaves any hard limit active.
    max_difference : float, tuple or None, default=None
        Maximum pairwise root mean squared difference of centered pilot
        effects within a group, on the response or logit scale. Give one
        limit for all predictors or one per predictor in tuple-key order.
        None disables the corresponding limit.
    min_group_size : int or None, default=None
        Minimum number of positive-weight training rows per group.
    min_group_fraction : float or None, default=None
        Minimum fraction of those training rows in each group, in (0, 1].
        Round up to whole rows and take the stricter of the two size limits.
    min_group_events : int or None, default=None
        Minimum count of the second class (`classes_[1]`) in each group.
        Binary classification only. Weight magnitudes do not affect counts.
    on_infeasible : {"raise", "stop"}, default="raise"
        Raise if no admissible merge remains before reaching n_groups,
        or stop early with more groups. The greedy search does not certify
        global infeasibility. A stopped cut must still meet all support limits.

    Notes
    -----
    A supported Ward cut is unchanged. Otherwise an exact search reassigns
    whole categories at the attained group count, keeping every distance
    constraint. Minimize the number of training rows moved, then the
    normalized within-group dispersion. Infeasibility raises ValueError.
    Search is exponential in the worst case and raises RuntimeError beyond
    1,000,000 states. Inspect `slope_reports_[feature]["support"]` for the
    effective minima, per-group counts and number of rows moved.
    """

    n_groups: int
    _: KW_ONLY
    weights: tuple[float, ...] | None = None
    max_difference: float | tuple[float | None, ...] | None = None
    on_infeasible: str = "raise"
    min_group_size: int | None = None
    min_group_fraction: float | None = None
    min_group_events: int | None = None

    def __post_init__(self):
        validate_positive_integer(self.n_groups, "n_groups")
        if self.n_groups < 2:
            raise ValueError("JointGroups requires n_groups of at least two.")
        for name in ("min_group_size", "min_group_events"):
            value = getattr(self, name)
            if value is not None:
                validate_positive_integer(value, name)
        fraction = self.min_group_fraction
        if fraction is not None and (
            isinstance(fraction, bool)
            or not isinstance(fraction, Real)
            or not isfinite(fraction)
            or not 0 < fraction <= 1
        ):
            raise ValueError("min_group_fraction must be a fraction in (0, 1].")
        if self.weights is not None:
            if not isinstance(self.weights, tuple):
                raise ValueError("weights must be a tuple in predictor order.")
            for weight in self.weights:
                _check_value(weight, "weights")
            if not any(self.weights):
                raise ValueError("weights must have positive sum.")
        limits = self.max_difference
        for limit in limits if isinstance(limits, tuple) else (limits,):
            if limit is not None:
                _check_value(limit, "max_difference")
        if self.on_infeasible not in ("raise", "stop"):
            raise ValueError("on_infeasible must be 'raise' or 'stop'.")

    def _options(self, size):
        if size < 2:
            raise ValueError("JointGroups requires at least two predictors.")
        weights = self.weights if self.weights is not None else (1.0,) * size
        if len(weights) != size:
            raise ValueError("Supply one entry in weights per predictor.")
        w = np.asarray(weights, dtype=float)
        w /= w.max()
        limits = self.max_difference
        if not isinstance(limits, tuple):
            limits = (limits,) * size
        if len(limits) != size:
            raise ValueError("Supply one max_difference per predictor.")
        return w / w.sum(), limits


def _joint_partition(config, pilot, predictors, columns, categories, counts, task):
    """Keep the original pilot distances for feasibility and decompose Ward loss."""
    weights, limits = config._options(len(predictors))
    z, intercepts, slopes, records = pilot
    allowed = None
    profiles, scaled, variables = [], [], []
    for key, cols, weight, limit in zip(predictors, columns, weights, limits):
        effect = _signatures(z[:, cols], intercepts, slopes[:, cols], records, "slopes")
        profiles.append(effect)
        if limit is not None:
            if allowed is None:
                allowed = np.ones((len(categories), len(categories)), dtype=bool)
            allowed &= cdist(effect, effect) <= limit

        centered = effect - np.average(effect, axis=0, weights=counts)
        total = float(counts @ np.sum(centered**2, axis=1))
        # Identical profiles can acquire tiny differences during averaging.
        if not np.any(effect != effect[0]):
            total = 0.0
        if not np.isfinite(total):
            raise ValueError("Non-finite joint dispersion. Check predictor scales.")
        scaled.append(
            centered / np.sqrt(total) if total > 0 else np.zeros_like(centered)
        )
        variables.append(
            {
                "predictor": key,
                "weight": float(weight),
                "max_difference": limit,
                "dispersion": total,
                "largest_difference": 0.0,
                "within_fraction": 0.0,
                "cost": 0.0,
            }
        )

    signatures = np.column_stack([s * np.sqrt(w) for s, w in zip(scaled, weights)])
    constrained = any(
        v is not None
        for v in (
            config.min_group_size,
            config.min_group_fraction,
            config.min_group_events,
        )
    )
    # Ward updates both its input centroids and its compatibility matrix.
    groups, merges = _ward(
        signatures.copy() if constrained else signatures,
        counts,
        config.n_groups,
        allowed=allowed.copy() if constrained and allowed is not None else allowed,
    )
    stopped = len(groups) > config.n_groups
    if stopped and config.on_infeasible == "raise":
        raise ValueError(
            f"max_difference stopped merging at {len(groups)} groups before "
            f"reaching {config.n_groups}. Relax the limits or use on_infeasible='stop'."
        )

    if constrained:
        groups, merges, support = enforce_support(
            config, signatures, counts, records, groups, merges, allowed, task
        )

    # Reconstruct each cost from its two child centroids. Profiles stay in
    # their original space so even zero-weight features have diagnostics.
    contributions = []
    for left, right, _ in merges:
        a, b = list(left), list(right)
        na, nb = counts[a].sum(), counts[b].sum()
        costs = []
        for s, variable in zip(scaled, variables):
            delta = np.average(s[a], axis=0, weights=counts[a]) - np.average(
                s[b], axis=0, weights=counts[b]
            )
            loss = float((na / (na + nb)) * nb * (delta @ delta))
            cost = variable["weight"] * loss
            variable["within_fraction"] += loss
            costs.append(cost)
        contributions.append(costs)

    for effect, variable in zip(profiles, variables):
        # Bound roundoff when the partition explains none of the variation.
        variable["within_fraction"] = min(1.0, variable["within_fraction"])
        variable["cost"] = variable["weight"] * variable["within_fraction"]
        variable["largest_difference"] = max(
            (float(pdist(effect[list(g)]).max()) for g in groups if len(g) > 1),
            default=0.0,
        )
    mapping, report = grouping_result(
        categories,
        counts,
        groups,
        merges,
        requested_group_count=int(config.n_groups),
        selection="joint",
        stop_reason="max_difference" if stopped else "requested_group_count",
        task=task,
        mode="slopes",
        variables=variables,
        cost_metric="weighted_fraction_of_dispersion",
        pilots=records,
        alpha=1.0,
        on_single_class="pooled",
    )
    for merge, costs in zip(report["merges"], contributions):
        merge["cost_by_predictor"] = costs
    if constrained:
        report["support"] = support
    return mapping, report
