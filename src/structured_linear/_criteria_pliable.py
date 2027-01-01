"""Fixed-map Pliable designs and the local curvature of their penalties."""

import numpy as np
from sklearn.utils.validation import validate_data

from ._criteria_utils import check_size
from .models._categorical_pliable import _CategoricalPliable
from .models._effects import expand
from .models._routing import _split


def _categorical_inputs(est, X):
    """Reuse fitted knots, maps and term routing, including shared missing flags."""
    X = validate_data(
        est,
        X,
        reset=False,
        dtype=object,
        ensure_all_finite="allow-nan" if est.splines_ else True,
    )
    raw, labels = _split(X, est.category_feature_, allow_nan=bool(est.splines_))
    x = expand(raw, est._keys, est.splines_)
    codes = np.array([est._lookup.get(label, -1) for label in labels])
    if np.any(codes < 0) or not np.array_equal(
        np.bincount(codes), est.category_counts_
    ):
        raise ValueError(
            "Provide the original training rows with matching category counts."
        )

    def route(mapping):
        return np.array([mapping[label] for label in est.categories_])[codes]

    levels = None
    if est.intercepts == "category":
        levels = codes
    elif est.intercepts == "group":
        levels = route(est.category_map_)
    if levels is not None and not levels.max():
        levels = None

    routes = {}
    maps = getattr(est, "slope_maps_", {})
    for key, block in zip(est._keys, est._blocks):
        mapping = maps.get(key, est.category_map_)
        if len(set(mapping.values())) > 1:
            routes.update(dict.fromkeys(block, route(mapping)))
    return x, levels, routes


def unpenalized_pliable(est, X, design):
    """Directions that can diverge without increasing the Pliable penalty."""
    if not est.alpha and not getattr(est, "intercept_penalty", 0):
        return design
    if isinstance(est, _CategoricalPliable):
        # Fit already requires both classes per free intercept. A positive
        # joint norm penalizes every slope and interaction, even at zero.
        if est.alpha and est.l1_ratio < 1:
            return None
        x, levels, _ = _categorical_inputs(est, X)
        start = 1 if levels is None else int(levels.max()) + 2
        if not est.alpha:
            # Only the category offsets have a ridge penalty.
            return np.column_stack((design[:, 0], design[:, start:]))
        main = design[:, :1] if est.intercept_penalty else design[:, :start]
    else:
        n_modifiers = len(est.modifier_indices_)
        main = design[:, : int(est._fit_intercept_) + n_modifiers]
        if est.l1_ratio < 1:
            return main if n_modifiers else None
        values, _ = est._prediction_input(X, "information_criteria")
        x = values[:, est.predictor_indices_]
    # Pure L1 acts on interactions alone, leaving all main slopes free.
    return np.column_stack((main, x))


def _active(beta, theta, group, l1):
    """Free directions on a fixed face of the nested Pliable penalty."""
    # The joint norm only pins beta if the *entire* row vanishes.
    # An individual zero in a nonzero theta row may move unless L1 pins it.
    mask = np.ones(1 + len(theta), dtype=bool)
    if group and not np.any(theta):
        mask[0] = beta != 0
        mask[1:] = False
    elif l1:
        mask[1:] = np.not_equal(theta, 0)
    return mask


def _add_norm_hessian(block, v, strength):
    """Accumulate the Hessian of strength * ||v|| on its smooth face."""
    if len(v) > 1:
        norm = np.linalg.norm(v)
        unit = v / norm
        block += (strength / norm) * (np.eye(len(v)) - np.outer(unit, unit))


def pliable_design(est, X, *, fitted=False):
    """Return a training design, sum-loss penalty curvature and local support size.

    A refit uses one slope per routed level without a redundant shared term.
    Local derivatives need the solver's actual coordinates (common term plus
    deviations) because their penalties differ. Centering design columns does
    not affect the trace when the intercept is free.
    """
    categorical = isinstance(est, _CategoricalPliable)
    if categorical:
        x, levels, routes = _categorical_inputs(est, X)
        intercept = True
        beta = est.coef_
        main_count = 0 if levels is None else int(levels.max()) + 1
    else:
        values, xp = est._prediction_input(X, "information_criteria")
        if xp is not np:
            raise TypeError("Pliable information criteria require a NumPy fit.")
        x = values[:, est.predictor_indices_].astype(float, copy=False)
        z = values[:, est.modifier_indices_].astype(float, copy=False)
        beta = est.coef_[est.predictor_indices_]
        intercept = est._fit_intercept_
        main_count = z.shape[1]

    group = est.alpha * (1 - est.l1_ratio)
    l1 = est.alpha * est.l1_ratio
    active_count = int(intercept) + main_count
    include_intercept = intercept and (fitted or not categorical or not main_count)
    width = int(include_intercept) + main_count
    blocks = []
    for j in range(x.shape[1]):
        if categorical:
            k = int(routes[j].max()) + 1 if j in routes else 0
        else:
            k = z.shape[1]
        # Nominal rows with fewer groups have padded zeros in the solver.
        theta = np.asarray(est.interaction_coef_[j, :k], dtype=float)
        active = _active(beta[j], theta, group, l1)
        active_count += int(active.sum())
        if not fitted:
            active[:] = True
            active[0] = not categorical or not k
        blocks.append((theta, active))
        width += int(active.sum())

    n = len(x)
    check_size(n, width)
    design = np.empty((n, width), order="F")
    warnings = []
    if categorical and (est.grouper_ is not None or getattr(est, "slope_reports_", {})):
        warnings.append("Conditional on the fitted Pliable maps.")
    penalty = None
    if fitted:
        if est.converged_:
            penalty = np.zeros((width, width))
        else:
            warnings.append("Local Pliable degrees of freedom require a converged fit.")

    if include_intercept:
        design[:, 0] = 1
    start = int(include_intercept)
    if categorical:
        for i in range(main_count):
            design[:, start + i] = levels == i
            if penalty is not None:
                penalty[start + i, start + i] = n * est.intercept_penalty
    else:
        design[:, start : start + main_count] = z
    start += main_count
    for j, (theta, active) in enumerate(blocks):
        stop = start
        if active[0]:
            design[:, stop] = x[:, j]
            stop += 1
        for i in np.flatnonzero(active[1:]):
            modifier = (routes[j] == i) if categorical else z[:, i]
            design[:, stop] = x[:, j] * modifier
            stop += 1
        if penalty is not None and group and stop > start + 1:
            v = np.r_[beta[j], theta][active]
            block = penalty[start:stop, start:stop]
            _add_norm_hessian(block, v, n * group)
            _add_norm_hessian(block[1:, 1:], v[1:], n * group)
        start = stop
    return design, penalty, active_count, warnings
