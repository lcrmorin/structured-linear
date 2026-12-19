"""Exact Gaussian merge increments for sharing all, slope, or intercept effects.

Category coefficients are estimated once as preprocessing. Schur complements
profile out the coefficients that remain category-specific. Subsequent merges
use these quadratic summaries; they do not fit downstream estimators.
"""

from dataclasses import dataclass
import numpy as np

from ._report import grouping_result
from ._validation import grouping_inputs, validate_group_count

MODES = ("full", "slopes", "intercepts")


@dataclass
class QuadraticGroup:
    members: tuple
    precision: np.ndarray
    centre: np.ndarray
    excess: float = 0.0

    def merge(self, other):
        delta = self.centre - other.centre
        covariance = np.linalg.inv(self.precision) + np.linalg.inv(other.precision)
        increment = float(delta @ np.linalg.solve(covariance, delta))
        precision = self.precision + other.precision
        # Update around the left centre to avoid large absolute cross-products.
        centre = self.centre + np.linalg.solve(
            precision, other.precision @ (other.centre - self.centre)
        )
        return (
            QuadraticGroup(
                tuple(sorted(self.members + other.members)),
                precision,
                centre,
                self.excess + other.excess + increment,
            ),
            increment,
        )


def estimate_categories(x, y, categories, anchor=None):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    categories = np.asarray(categories)
    anchor = np.zeros(x.shape[1]) if anchor is None else np.asarray(anchor, float)
    estimates = {}
    for category in np.unique(categories):
        mask = categories == category
        design = np.column_stack([np.ones(mask.sum()), x[mask] - anchor])
        coef, _, rank, _ = np.linalg.lstsq(design, y[mask], rcond=None)
        if rank != design.shape[1]:
            estimates[int(category)] = dict(status="unidentified", rows=int(mask.sum()))
            continue
        _, triangular = np.linalg.qr(design, mode="reduced")
        inverse = np.linalg.inv(triangular)
        residual = y[mask] - design @ coef
        estimates[int(category)] = dict(
            status="estimated",
            rows=int(mask.sum()),
            coefficients=coef,
            inverse_gram=inverse @ inverse.T,
            sse=float(residual @ residual),
        )
    return estimates


def indices(mode, width):
    if mode == "full":
        return np.arange(width)
    if mode == "slopes":
        return np.arange(1, width)
    if mode == "intercepts":
        return np.array([0])
    raise ValueError(mode)


def initial_groups(estimates, mode):
    groups = []
    for category, estimate in estimates.items():
        if estimate["status"] != "estimated":
            raise ValueError("Category effects are not identifiable")
        selected = indices(mode, len(estimate["coefficients"]))
        # Inverse of the selected covariance block is the profiled precision,
        # not the selected block of the original precision.
        precision = np.linalg.inv(estimate["inverse_gram"][np.ix_(selected, selected)])
        groups.append(
            QuadraticGroup((category,), precision, estimate["coefficients"][selected])
        )
    return groups


def _merge_states(estimates, mode, min_groups):
    groups = initial_groups(estimates, mode)
    baseline = sum(e["sse"] for e in estimates.values())
    width = len(next(iter(estimates.values()))["coefficients"])
    shared = len(indices(mode, width))
    free = len(groups) * (width - shared)

    def state():
        return dict(
            partition=sorted([list(g.members) for g in groups]),
            sse=baseline + sum(g.excess for g in groups),
            coefficient_count=free + shared * len(groups),
        )

    states = [state()]
    merges = []
    while len(groups) > min_groups:
        candidates = []
        for i, left in enumerate(groups):
            for j in range(i + 1, len(groups)):
                merged, increment = left.merge(groups[j])
                candidates.append((increment, merged.members, i, j, merged))
        cost, _, i, j, merged = min(candidates, key=lambda row: row[:2])
        merges.append((groups[i].members, groups[j].members, cost))
        groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [merged]
        states.append(state())
    return states, merges


def group_categories(
    x, y, categories, *, mode="full", n_groups=None, anchor=None, return_report=False
):
    """Return a training-derived map from original labels to integer group IDs.

    Use a finite numeric predictor matrix, a continuous response, and string
    or finite numeric category labels. Each category must identify its own
    linear equation. The shared intercept is evaluated at the common anchor
    (zero by default). Full mode shares the entire equation, slopes mode keeps
    category-specific intercepts, and intercepts mode keeps category-specific
    slopes.

    Select the requested number of groups on the greedy merge path, or use
    Gaussian BIC over that path when n_groups is None. A numerical residual
    floor handles exact fits. Fit this grouper on training data and reuse its
    map for downstream fitting and prediction. With return_report=True,
    return the map and its grouping report as a tuple. Unseen categories are absent
    from the map. Group IDs start at zero and follow first category occurrence.
    """
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("mode must be 'full', 'slopes', or 'intercepts'")
    x, y, labels, codes = grouping_inputs(x, y, categories)
    if anchor is not None:
        anchor = np.asarray(anchor, dtype=float)
        if anchor.shape != (x.shape[1],) or not np.isfinite(anchor).all():
            raise ValueError("anchor must contain one finite value per predictor")

    if n_groups is not None:
        validate_group_count(n_groups, len(labels))

    estimates = estimate_categories(x, y, codes, anchor=anchor)
    unidentified = [
        labels[code]
        for code, estimate in estimates.items()
        if estimate["status"] != "estimated"
    ]
    if unidentified:
        raise ValueError(f"Category effects are not identifiable for {unidentified!r}")
    states, merges = _merge_states(estimates, mode, n_groups or 1)
    bic_by_group_count = None
    if n_groups is not None:
        chosen = states[-1]
    else:
        residual_floor = (
            np.finfo(float).eps * max(float(np.max(np.abs(y))), np.finfo(float).tiny)
        ) ** 2

        def bic(state):
            mse = max(state["sse"] / len(y), residual_floor, np.finfo(float).tiny)
            score = len(y) * np.log(mse) + state["coefficient_count"] * np.log(len(y))
            return float(score)

        bic_by_group_count = {len(state["partition"]): bic(state) for state in states}
        chosen = min(
            states,
            key=lambda state: (
                bic_by_group_count[len(state["partition"])],
                len(state["partition"]),
            ),
        )
    mapping, report = grouping_result(
        labels,
        np.bincount(codes),
        chosen["partition"],
        merges,
        requested_group_count=int(n_groups) if n_groups is not None else None,
        selection="fixed" if n_groups is not None else "bic",
        stop_reason=(
            "requested_group_count" if n_groups is not None else "path_complete"
        ),
        cost_metric="squared_error_increase",
        overlap=None,
        bic_by_group_count=bic_by_group_count,
    )
    return (mapping, report) if return_report else mapping
