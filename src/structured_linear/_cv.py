"""Paired comparisons on development rows with optional partition stability."""

import warnings
from collections.abc import Mapping
from itertools import combinations
from numbers import Integral, Real

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, log_loss, mean_squared_error

from ._alignment import _check_order
from .evaluation import _labels
from .groupers._fixed import FixedGrouper
from .inspection import _fitted
from .selection import effective_degrees_of_freedom


def _number(value, name, lower=0, upper=np.inf):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not lower <= value <= upper
    ):
        raise ValueError(
            f"Invalid {name}. Expected a finite number in [{lower}, {upper}]."
        )
    return float(value)


def _codes(mapping, common):
    # Recode independently so 0 and "0" are distinct even in mixed labels.
    codes = {}
    return [codes.setdefault(mapping[k], len(codes)) for k in common]


def _stability(partitions):
    """Average over fold pairs within each feature, then over features."""
    keys = list(partitions[0])
    if not all(set(row) == set(keys) for row in partitions):
        raise ValueError("Supply the same map keys for each fold of a model.")
    details = {}
    for key in keys:
        scores, counts = [], []
        for a, b in combinations(partitions, 2):
            left, right = a[key], b[key]
            common = [k for k in left if k in right]
            if len(common) >= 2:
                counts.append(len(common))
                scores.append(
                    float(
                        adjusted_rand_score(_codes(left, common), _codes(right, common))
                    )
                )
        details[key] = {
            "mean_ari": float(np.mean(scores)) if scores else None,
            "comparisons": len(scores),
            "min_common": min(counts, default=None),
            "max_common": max(counts, default=None),
        }
    means = [v["mean_ari"] for v in details.values()]
    return (float(np.mean(means)) if means and None not in means else None), details


def select_by_cv(records, *, loss_tolerance=0.0, min_stability=None):
    """Choose among models using matched out-of-fold losses and training diagnostics.

    Parameters
    ----------
    records : iterable of dict
        One row per model and fold with keys model (name), fold (ID), n
        (assessment size), loss (nonnegative mean per observation), and
        optionally converged (default True), effective_df and maps. Supply
        identical assessment rows for each model in a fold. A map is a
        dict from feature to {category: group ID}. Include only learned
        partitions and individually supported categories. Omit maps for
        shared models. Map keys must be consistent across folds.
    loss_tolerance : float, default=0
        Absolute allowance above the lowest eligible observation-weighted
        mean loss. Among candidates inside it, prefer lower median effective
        degrees of freedom, then lower loss, then input order. If any of
        those candidates lacks a complete EDF series, use loss alone.
    min_stability : float or None, default=None
        Minimum mean adjusted Rand index across learned maps. No filter by
        default. Models without learned partitions are exempt. Undefined
        stability of a learned partition fails an enabled filter.

    Returns
    -------
    dict
        Selected name, unrestricted converged loss_winner, per-model summary
        and selection settings. A failed fold excludes the candidate. A
        missing selection is None. All candidates must cover the same folds.
        This function does not fit models or estimate final test performance.
    """
    tol = _number(loss_tolerance, "loss_tolerance")
    if min_stability is not None:
        min_stability = _number(min_stability, "min_stability", -1, 1)
    panels, sizes = {}, {}
    for row in records:
        if (
            not isinstance(row, Mapping)
            or not {"model", "fold", "n", "loss"} <= row.keys()
        ):
            raise ValueError("Each row needs model, fold, n and loss.")
        name, fold, n = row["model"], row["fold"], row["n"]
        if not isinstance(name, str) or not name:
            raise ValueError("Model names must be nonempty strings.")
        if (
            not isinstance(fold, (str, Integral))
            or isinstance(fold, bool)
            or not isinstance(n, Integral)
            or isinstance(n, bool)
            or n <= 0
        ):
            raise ValueError(
                "Supply a string or integer fold ID and a positive integer n."
            )
        if sizes.setdefault(fold, int(n)) != n:
            raise ValueError("Each fold needs matched assessment sizes.")
        panel = panels.setdefault(name, {})
        if fold in panel:
            raise ValueError("Duplicate model and fold.")
        edf, maps = row.get("effective_df"), row.get("maps", {})
        ok = row.get("converged", True)
        if not isinstance(ok, (bool, np.bool_)):
            raise ValueError("converged must be boolean.")  # noqa: TRY004 (invalid record)
        if not isinstance(maps, Mapping) or any(
            not isinstance(m, Mapping) for m in maps.values()
        ):
            raise ValueError("maps must map features to category maps.")
        panel[fold] = (
            _number(row["loss"], "loss"),
            None if edf is None else _number(edf, "effective_df"),
            maps,
            bool(ok),
        )
    if len(sizes) < 2:
        raise ValueError("At least two assessment folds are required.")
    summary = []
    for name, panel in panels.items():
        if panel.keys() != sizes.keys():
            raise ValueError("Each model must cover the same folds.")
        losses, edfs, maps, flags = zip(*(panel[f] for f in sizes))
        ari, details = _stability(maps)
        eligible = all(flags) and (
            not details
            or min_stability is None
            or (ari is not None and ari >= min_stability)
        )
        summary.append(
            {
                "model": name,
                "n": sum(sizes.values()),
                "folds": len(sizes),
                "loss": float(np.average(losses, weights=list(sizes.values()))),
                "effective_df": None if None in edfs else float(np.median(edfs)),
                "stability": ari,
                "by_feature": details,
                "converged": all(flags),
                "eligible": eligible,
                "shortlisted": False,
            }
        )
    converged = [r for r in summary if r["converged"]]
    eligible = [r for r in summary if r["eligible"]]
    winner = min(converged, key=lambda r: r["loss"])["model"] if converged else None
    selected = None
    if eligible:
        limit = min(r["loss"] for r in eligible) + tol
        choices = [r for r in eligible if r["loss"] <= limit]
        for r in choices:
            r["shortlisted"] = True
        use_df = all(r["effective_df"] is not None for r in choices)
        selected = min(
            choices, key=lambda r: (r["effective_df"] if use_df else 0, r["loss"])
        )["model"]
    return {
        "selected": selected,
        "loss_winner": winner,
        "loss_tolerance": tol,
        "min_stability": min_stability,
        "summary": summary,
    }


def _maps(fit):
    if hasattr(fit, "slope_maps_"):
        return {key: fit.slope_maps_[key] for key in fit.slope_reports_}
    if hasattr(fit, "cluster_labels_"):
        return {"fusion": dict(zip(fit.segments_, fit.cluster_labels_))}
    if getattr(fit, "grouper_", None) is not None and not isinstance(
        fit.grouper_, FixedGrouper
    ):
        return {"category": fit.category_map_}
    return {}


def _indices(values, n):
    idx = np.asarray(values)
    if idx.shape == (n,) and idx.dtype.kind == "b":
        idx = np.flatnonzero(idx)
    if (
        idx.ndim != 1
        or not idx.size
        or idx.dtype.kind not in "iu"
        or idx.min() < 0
        or idx.max() >= n
        or np.unique(idx).size != idx.size
    ):
        raise ValueError("Supply unique, nonempty in-bounds fold indices.")
    return idx


def _take(X, idx):
    if isinstance(X, (list, tuple)):
        # NumPy would coerce distinct category labels such as 1 and "1".
        return [X[int(i)] for i in idx]
    return X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]


def _fit_fold(template, X, y):
    # Local estimators inside GroupedModel may report failure only by warning.
    # Record that outcome even if the caller suppresses warnings, then replay
    # the warnings under the caller's filters.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = clone(template).fit(X, y)
    for warning in caught:
        warnings.warn(warning.message, stacklevel=3)
    fit = _fitted(model)
    failed = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, fit, bool(getattr(fit, "converged_", True)) and not failed


def cross_validate_models(
    models,
    X,
    y,
    *,
    cv,
    groups=None,
    compute_edf=True,
    loss_tolerance=0.0,
    min_stability=None,
):
    """Clone and fit Structured Linear models inside paired development folds.

    Pass a mapping from names to unfitted estimators, unweighted dense
    development data and a splitter or iterable of (train, assessment)
    indices. Specify chronological ordering and any maturity gap yourself.
    Assessment rows may occur once at most. When groups are supplied, an
    entity cannot appear on both sides of any split. Keep test data separate.

    The result extends select_by_cv with fold records, the loss metric
    (binary log loss for classes_[1] or mean squared error), and an oof
    prediction array per model, with NaN for rows never assessed. EDF is
    measured on training rows. Predictions come from the original fitted models.
    A false converged_ flag or ConvergenceWarning during fitting excludes
    the candidate from selection, including warnings from local estimators.
    Set compute_edf=False for models without EDF support, including pooled
    fallback rows in GroupedModel. In that case select by eligible loss.
    Use select_by_cv directly for custom pipelines or externally pooled levels.
    """
    if not isinstance(models, Mapping) or not models:
        raise ValueError("Supply a nonempty mapping of models.")
    if not isinstance(compute_edf, (bool, np.bool_)):
        raise TypeError("compute_edf must be boolean.")
    _check_order(X, y, groups)
    target = np.asarray(y)
    if not len(X) or target.shape != (len(X),):
        raise ValueError("Supply one target per observation.")
    if groups is not None:
        groups = _labels(groups, "groups")
        if len(groups) != len(X):
            raise ValueError("Supply one group per observation.")
    if hasattr(cv, "split"):
        cv = cv.split(X, y) if groups is None else cv.split(X, y, groups)
    seen = np.zeros(len(X), dtype=bool)
    records, task = [], None
    oof = {key: np.full(len(X), np.nan) for key in models}
    for fold, (train, hold) in enumerate(cv, 1):
        train, hold = _indices(train, len(X)), _indices(hold, len(X))
        if np.intersect1d(train, hold).size or np.any(seen[hold]):
            raise ValueError(
                "Overlapping train/assessment rows or repeated assessment."
            )
        if groups is not None and set(groups[train]).intersection(groups[hold]):
            raise ValueError("An entity appears on both sides of a fold.")
        seen[hold] = True
        xt, yt, xv = _take(X, train), _take(y, train), _take(X, hold)
        for name, template in models.items():
            model, fit, converged = _fit_fold(template, xt, yt)
            classes = tuple(fit.classes_) if hasattr(fit, "classes_") else ()
            if task is None:
                task = classes
            if classes != task:
                raise ValueError("All models and folds need the same task and labels.")
            if classes:
                if len(classes) != 2 or not np.isin(target[hold], classes).all():
                    raise ValueError(
                        "Assessment labels must match the binary training task."
                    )
                pred = model.predict_proba(xv)[:, 1]
                loss = log_loss(target[hold] == classes[1], pred, labels=[False, True])
            else:
                pred = model.predict(xv)
                loss = mean_squared_error(target[hold], pred)
            oof[name][hold] = pred
            records.append(
                {
                    "model": name,
                    "fold": fold,
                    "n": len(hold),
                    "loss": float(loss),
                    "effective_df": effective_degrees_of_freedom(model, xt, yt)
                    if compute_edf
                    else None,
                    "converged": converged,
                    "maps": _maps(fit),
                }
            )
    result = select_by_cv(
        records, loss_tolerance=loss_tolerance, min_stability=min_stability
    )
    result.update(
        folds=records, oof=oof, metric="log_loss" if task else "mean_squared_error"
    )
    return result
