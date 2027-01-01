"""Named one-term and numerical joint separation checks for binary designs."""

import numpy as np
from scipy.optimize import linprog

from ._category_fusion import _FUSION_COLUMNS, _CategoryFusion
from ._criteria_likelihood import _margin_certificate, orthogonal_basis
from ._fused import _FusedScorecard
from ._pliable import _PliableBase
from ._shared import _DataSharedLasso
from .models._categorical_pliable import _CategoricalPliable
from .models._grouped import GroupedModel


def _categorical_names(est, names):
    # The refit omits the redundant global intercept if it has level dummies.
    levels = []
    if est.intercepts == "category":
        feature = names[est.category_feature_]
        levels = [f"{feature}={label}" for label in est.categories_]
    elif est.intercepts == "group":
        levels = [f"group={g}" for g in sorted(set(est.category_map_.values()))]
    yield from levels if len(levels) > 1 else ["intercept"]
    maps = getattr(est, "slope_maps_", {})
    terms = est._term_names()
    for key, block in zip(est._keys, est._blocks):
        groups = sorted(set(maps.get(key, est.category_map_).values()))
        for j in block:
            if len(groups) > 1:
                for g in groups:
                    yield f"{terms[j]} [group={g}]"
            else:
                yield terms[j]
        if key in est.splines_:
            yield terms[block.stop]


def _terms(est, X):
    """Enumerate the conditional (unpenalized) design in its column order."""
    names = getattr(est, "feature_names_in_", None)
    if names is None:
        names = [f"x{i}" for i in range(est.n_features_in_)]
    if isinstance(est, _CategoricalPliable):
        yield from _categorical_names(est, names)
    elif isinstance(est, _PliableBase):
        if est._fit_intercept_:
            yield "intercept"
        modifiers = [names[i] for i in est.modifier_indices_]
        yield from modifiers
        for i in est.predictor_indices_:
            yield names[i]
            for z in modifiers:
                yield f"{names[i]} * {z}"
    elif isinstance(est, _FusedScorecard):
        yield "intercept"
        for name, levels, scores in zip(names, est.bin_levels_, est.bin_scores_):
            for cut in np.flatnonzero(np.diff(scores)):
                yield f"{name} after bin {levels[cut]}"
    elif isinstance(est, GroupedModel):
        _, routes = est._routes(X)
        for group in routes:
            if est.estimator_.fit_intercept:
                yield f"intercept [group={group}]"
            for j, name in enumerate(names):
                if j != est.group_feature_:
                    yield f"{name} [group={group}]"
    else:
        segment = names[est.segment_feature_]
        features = [n for j, n in enumerate(names) if j != est.segment_feature_]
        if isinstance(est, _DataSharedLasso):
            yield "intercept"
            for j in np.flatnonzero(est.shared_coef_):
                yield features[j]
            for i, j in zip(*np.nonzero(est.segment_deviations_)):
                yield f"{features[j]} [{segment}={est.segments_[i]}]"
        elif isinstance(est, _CategoryFusion):
            base = ["intercept", *features]
            mask = np.zeros(len(base), dtype=bool)
            mask[_FUSION_COLUMNS[est.fusion_mode]] = True
            for i in range(est.n_clusters_):
                for j in np.flatnonzero(mask):
                    yield f"{base[j]} [cluster={i}]"
            for level in est.segments_:
                for j in np.flatnonzero(~mask):
                    yield f"{base[j]} [{segment}={level}]"


def single_terms(est, X, design, y):
    """Check both orientations of each column with an admissible threshold."""
    has_intercept = True
    if isinstance(est, _PliableBase):
        has_intercept = est._fit_intercept_
    elif isinstance(est, GroupedModel):
        has_intercept = est.estimator_.fit_intercept
    positive = y == 1
    terms = []
    for j, (name, x) in enumerate(zip(_terms(est, X), design.T, strict=True)):
        if x.min() == x.max():
            continue
        a, b = x[~positive], x[positive]
        for sign, lower, upper in [(1, a, b), (-1, b, a)]:
            lo, hi = float(lower.max()), float(upper.min())
            if lo > hi or (not has_intercept and not lo <= 0 <= hi):
                continue
            # Both class extrema are finite. A strict gap can still have
            # a midpoint that rounds to an endpoint in machine arithmetic.
            threshold = 0.0
            if has_intercept:
                threshold = lo if lo == hi else 0.5 * lo + 0.5 * hi
            complete = lo < hi if has_intercept else lo < 0 < hi
            support = np.ones(len(x), dtype=bool) if complete else x != threshold
            terms.append(
                {
                    "term": str(name),
                    "column": j,
                    "direction": "positive" if sign == 1 else "negative",
                    "threshold": threshold,
                    "status": "complete" if complete else "quasi",
                    "support": int(support.sum()),
                    "events": int(y[support].sum()),
                }
            )
    return terms


def _strict_direction(design, y):
    """Check if a weak separator can be improved to one with no ties."""
    n, p = design.shape
    # A strict direction is feasible iff a rescaling gives margin >= 1.
    # Infeasibility on any subset excludes complete separation everywhere.
    if p > 256:
        return None
    scale = np.max(np.abs(design), axis=0)
    scale[scale == 0] = 1
    signs = 2 * y - 1
    minority = np.flatnonzero(y == (y.mean() < 0.5))
    rows = np.union1d(
        minority[:: 1 + len(minority) // 1024], np.arange(0, n, 1 + n // 1024)
    )
    for _ in range(4):
        fit = linprog(
            np.zeros(p),
            A_ub=-signs[rows, None] * (design[rows] / scale),
            b_ub=-np.ones(len(rows)),
            bounds=(None, None),
            method="highs-ds",
        )
        if fit.status == 2:
            return False
        if not fit.success:
            return None
        margins = signs * (design @ (fit.x / scale))
        if not np.isfinite(margins).all():
            return None
        if margins.min() > 0.5:
            return True
        bad = np.flatnonzero(margins <= 0.5)
        rows = np.union1d(rows, bad[np.argsort(margins[bad])[:512]])
    return None


def diagnose(est, X, design, y, warnings):
    if not np.isfinite(design).all():
        raise ValueError("Separation diagnostics require finite design columns.")
    terms = single_terms(est, X, design, y)
    if any(t["status"] == "complete" for t in terms):
        status = "complete"
    elif terms:
        status = "quasi"
    else:
        basis = orthogonal_basis(design)
        if basis.shape[1] < design.shape[1]:
            warnings.append("Aliased or unsupported columns reduce the design rank.")
        status = (
            "overlap"
            if not basis.shape[1]
            else _margin_certificate(basis * (2 * y - 1)[:, None], y)
        )
    if status == "quasi":
        strict = _strict_direction(design, y)
        if strict:
            status = "complete"
        elif strict is None:
            warnings.append(
                "A tied separator exists. Complete separation is unresolved."
            )
    if status == "inconclusive":
        warnings.append(
            "The numerical search established neither overlap nor separation."
        )
    if status in ("complete", "quasi") and not any(
        t["status"] == status for t in terms
    ):
        warnings.append("Separation requires a combination of design columns.")
    label = est.classes_[1]
    return {
        "status": status,
        "n_obs": len(y),
        "events": int(y.sum()),
        "positive_label": label.item() if isinstance(label, np.generic) else label,
        "terms": terms,
        "warnings": warnings,
    }
