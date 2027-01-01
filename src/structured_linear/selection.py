"""Likelihood diagnostics conditional on a fitted model's structure."""

from collections.abc import Mapping

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

from ._alignment import _check_order
from ._category_fusion import _FUSION_COLUMNS, _CategoryFusion
from ._criteria_likelihood import (
    likelihood,
    local_df,
    orthogonal_basis,
    overlap_at_fit,
)
from ._criteria_pliable import pliable_design, unpenalized_pliable
from ._criteria_structured import structured_design
from ._criteria_utils import check_size
from ._fused import _FusedScorecard
from ._model_tools import _criteria_settings
from ._pliable import _PliableBase
from ._separation import diagnose, single_terms
from ._shared import _DataSharedLasso
from ._solver import _namespace
from .inspection import _fitted
from .models._categorical_pliable import _CategoricalPliable
from .models._grouped import GroupedModel


def _logistic_strength(model):
    """Sum-loss curvature for a binary unweighted sklearn L2 fit."""
    if (
        getattr(model, "solver_", model.solver) == "liblinear"
        or getattr(model, "multi_class", None) == "multinomial"
        or getattr(model, "l1_ratio", None)
        or getattr(model, "penalty", None) in ("l1", "elasticnet")
    ):
        return None
    if getattr(model, "penalty", "l2") is None:
        return 0.0
    # scikit-learn 1.10 accepts alpha in place of its reciprocal C.
    if getattr(model, "C", "deprecated") == "deprecated":
        return model.alpha
    return 1.0 / model.C


def _grouped_design(est, X, fitted):
    """Independent equations with one common Gaussian noise variance."""
    x, routes = est._routes(X)
    if any(row["fallback"] for row in est.group_report_):
        raise ValueError("Information criteria do not support pooled fallback rows.")
    if {r["group"]: r["count"] for r in est.group_report_} != {
        g: len(rows) for g, rows in routes.items()
    }:
        raise ValueError("Supply the original training groups and counts.")
    model = est.estimator_
    if type(model) not in (LinearRegression, Ridge, LogisticRegression):
        raise TypeError(
            "GroupedModel requires LinearRegression, Ridge or LogisticRegression."
        )
    if (
        getattr(model, "positive", False)
        or getattr(model, "class_weight", None) is not None
    ):
        raise ValueError("Use unconstrained, unweighted local regressions.")
    d = int(model.fit_intercept)
    p = x.shape[1] + d
    width = p * len(routes)
    check_size(len(x), width)
    design = np.zeros((len(x), width))
    penalty = np.zeros((width, width)) if fitted else None
    warnings = []
    strength = 0.0
    active = width
    if isinstance(model, Ridge):
        strength = model.alpha
    elif isinstance(model, LogisticRegression):
        strength = _logistic_strength(model)
        if strength is None:
            active = None
            penalty = None
            warnings.append("Local EDF requires ordinary binary logistic or L2 fits.")
    if strength is not None and any(
        getattr(m, "n_iter_", None) is not None
        and getattr(m, "max_iter", None) is not None
        and np.max(m.n_iter_) >= m.max_iter
        for m in est.models_.values()
    ):
        penalty = None
        warnings.append(
            "A local solver exhausted its iteration budget. Check convergence."
        )
    for i, rows in enumerate(routes.values()):
        start = i * p
        design[rows, start : start + d] = 1
        design[rows, start + d : start + p] = x[rows]
        if penalty is not None:
            j = np.arange(start + d, start + p)
            penalty[j, j] = strength
    return design, penalty, active, warnings


def _design(est, X, fitted):
    if isinstance(est, (_PliableBase, _CategoricalPliable)):
        return pliable_design(est, X, fitted=fitted)
    if isinstance(est, (_CategoryFusion, _DataSharedLasso, _FusedScorecard)):
        return structured_design(est, X, fitted=fitted)
    if isinstance(est, GroupedModel):
        return _grouped_design(est, X, fitted)
    raise TypeError("Supply a fitted Structured Linear estimator.")


def _unpenalized_design(est, X, design):
    """The penalty's null space, not its local Hessian's null space."""
    if isinstance(est, (_PliableBase, _CategoricalPliable)):
        return unpenalized_pliable(est, X, design)
    if isinstance(est, _CategoryFusion):
        # All clusters may move together. In partial fusion, keep every
        # category-specific coordinate outside the penalty as well.
        if est.n_clusters_ == 1:
            return design
        q = len(range(est.n_features_in_)[_FUSION_COLUMNS[est.fusion_mode]])
        stop = q * est.n_clusters_
        common = design[:, :stop].reshape(len(X), est.n_clusters_, q).sum(axis=1)
        return np.column_stack((common, design[:, stop:]))
    if isinstance(est, GroupedModel) and _logistic_strength(est.estimator_) == 0:
        return design
    # Sparse families only leave the intercept free. Independent L2
    # logistic fits require both classes within each supported group.
    return None


def _response(est, X, y):
    _check_order(X, y)
    if _namespace(X) is not np or _namespace(y) is not np:
        raise TypeError("Information criteria require NumPy-compatible CPU inputs.")
    y = np.asarray(y)
    if y.ndim != 1 or len(y) == 0 or len(y) != len(X):
        raise ValueError("Supply one training outcome per row.")
    if not isinstance(est, GroupedModel):
        if not hasattr(est, "_criteria_training"):
            raise ValueError(
                "Refit with 0.5.0 or later to record training size and weight usage."
            )
        n, weighted, settings = est._criteria_training
        if _namespace(getattr(est, "coef_", est.intercept_)) is not np:
            raise TypeError("Information criteria require a CPU NumPy fit.")
        if settings != _criteria_settings(est):
            raise ValueError("Refit after changing penalty or design settings.")
        if weighted:
            raise ValueError(
                "Information criteria require a fit without sample_weight."
            )
        if n != len(y):
            raise ValueError(f"Supply all {n} training rows.")
    if hasattr(est, "classes_"):
        classes = np.asarray(est.classes_)
        if len(classes) != 2 or not np.isin(y, classes).all() or len(np.unique(y)) != 2:
            raise ValueError("Training labels must contain both fitted classes.")
        return (y == classes[1]).astype(float), True
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Training outcomes must be finite.")
    return y, False


def _linear_predictor(est, X, binary):
    if not binary:
        return np.asarray(est.predict(X), dtype=float)
    if isinstance(est, GroupedModel):
        x, routes = est._routes(X)
        eta = np.empty(len(x))
        for group, rows in routes.items():
            model = est.models_[group]
            eta[rows] = model.decision_function(x[rows])
            if getattr(model, "multi_class", None) == "multinomial":
                eta[rows] *= 2
        return eta
    return np.asarray(est.decision_function(X), dtype=float)


def separation_diagnostics(model, X, y):
    """Check the conditional binary training design for logistic separation.

    Supply the fitted model and its original unweighted training rows as
    for information_criteria. The positive label is classes_[1]. The model,
    its learned groups and its knots stay fixed. No likelihood is fitted.

    The returned dict contains status, n_obs, events, positive_label, terms
    and warnings. Status is complete for strictly separating margins, quasi
    for a separator with ties, overlap for a numerical certificate of positive
    balancing weights, or inconclusive if the bounded search cannot decide.
    Read warnings if strict separation could not be excluded. These numerical
    checks use the estimable span of the unpenalized conditional design.

    Each entry in terms gives a design column, name, direction and threshold.
    A positive direction puts the positive class above the threshold, a
    negative one below. Without an intercept the threshold is zero. Support
    counts observations off the boundary, events counts positives among them.
    An empty list does not exclude multivariate separation.
    """
    est = _fitted(model)
    if not hasattr(est, "classes_"):
        raise ValueError("Separation diagnostics require a binary classifier.")
    y, _ = _response(est, X, y)
    design, _, _, warnings = _design(est, X, False)
    return diagnose(est, X, design, y, warnings)


def information_criteria(model, X, y, *, method="refit"):
    """Assess one fitted structure on its original, unweighted training rows.

    Parameters
    ----------
    model : estimator
        A fitted Structured Linear estimator. GroupedModel supports independent
        LinearRegression, Ridge and LogisticRegression without pooled rows.
    X, y : array-like
        Original training features and response. Row identity remains the
        caller's responsibility. Supply dense CPU inputs.
    method : {"refit", "fitted"}, default="refit"
        Refit by maximum likelihood holding the structure fixed, or evaluate
        the unchanged fit and estimate its local effective degrees of freedom.
        Neither operation modifies the model.

    Returns
    -------
    dict
        Likelihood, deviance, design dimensions, effective_df, criteria and
        warnings. AIC, AICc and BIC apply only to the conditional refit.
        The fitted method reports a separate approximate aic_edf when possible.
        Undefined quantities are None. Search costs are excluded.
    """
    if method not in ("refit", "fitted"):
        raise ValueError("method must be 'refit' or 'fitted'.")
    est = _fitted(model)
    if not isinstance(
        est,
        (
            _PliableBase,
            _CategoricalPliable,
            _CategoryFusion,
            _DataSharedLasso,
            _FusedScorecard,
            GroupedModel,
        ),
    ):
        raise TypeError("Supply a fitted Structured Linear estimator.")
    y, binary = _response(est, X, y)
    n = len(y)
    fitted = method == "fitted"
    x, penalty, active, warnings = _design(est, X, fitted)
    basis = orthogonal_basis(x)
    rank = basis.shape[1]
    result = {
        "family": "bernoulli" if binary else "gaussian",
        "method": method,
        "status": "unavailable",
        "n_obs": n,
        "nominal_params": x.shape[1],
        "rank": rank,
        "active_count": active,
        "effective_df": None,
        "n_params": None,
        "log_likelihood": None,
        "deviance": None,
        "aic": None,
        "aicc": None,
        "bic": None,
        "aic_edf": None,
        "warnings": warnings,
    }
    warnings.append("Search and tuning costs are excluded.")
    if rank < x.shape[1]:
        warnings.append("Aliased or unsupported columns reduce the design rank.")
    if not getattr(est, "converged_", True):
        warnings.append("Original fit did not converge. Excluded from comparison.")
        return result
    eta = _linear_predictor(est, X, binary) if fitted else None
    ll, deviance, error = likelihood(y, binary, basis, eta)
    if error:
        if binary and not fitted:
            terms = single_terms(est, X, x, y)
            if terms:
                names = ", ".join(t["term"] for t in terms[:5])
                error += (
                    f" Separating terms include {names}. See separation_diagnostics."
                )
        warnings.append(error)
        # A Gaussian smoother can still have a derivative when the
        # residual variance vanishes and likelihood criteria do not exist.
        if not binary:
            result["effective_df"] = (
                local_df(x, eta, binary, penalty, rank) if fitted else float(rank)
            )
        return result
    result.update(log_likelihood=ll, deviance=deviance)
    if fitted and binary and penalty is not None:
        free = _unpenalized_design(est, X, x)
        if free is not None:
            q = basis if free is x else orthogonal_basis(free)
            if not overlap_at_fit(q, y, eta):
                warnings.append(
                    "Cannot rule out separation along unpenalized directions. "
                    "Local EDF unavailable."
                )
                return result
    if fitted:
        df = local_df(x, eta, binary, penalty, rank)
        if df is None:
            warnings.append("No reliable local effective degrees of freedom.")
            return result
        warnings.append("Local trace approximation conditional on the active set.")
        result.update(
            status="ok", effective_df=df, aic_edf=-2 * ll + 2 * (df + int(not binary))
        )
        return result

    k = rank + int(not binary)
    aic = -2 * ll + 2 * k
    result.update(
        status="ok",
        effective_df=float(rank),
        n_params=k,
        aic=aic,
        bic=float(-2 * ll + np.log(n) * k),
    )
    if n > k + 1:
        result["aicc"] = aic + 2 * k * (k + 1) / (n - k - 1)
        if binary:
            warnings.append(
                "Bernoulli AICc uses the conventional approximate correction."
            )
    else:
        warnings.append("AICc requires n_obs > n_params + 1.")
    return result


def effective_degrees_of_freedom(model, X, y):
    """Return local fitted mean degrees of freedom, or None if unavailable."""
    return information_criteria(model, X, y, method="fitted")["effective_df"]


def compare_information_criteria(models, X, y, *, method="refit"):
    """Compare named candidates on common training rows in input order.

    Supply a nonempty mapping of names to fitted models with the same task.
    Return one record per name with deltas from each available minimum.
    Missing criteria are excluded separately. No estimator is selected or
    mutated. Use validation data separately to tune predictive performance.
    """
    if not isinstance(models, Mapping) or not models:
        raise ValueError("Supply a nonempty mapping of names to fitted models.")
    if len({hasattr(_fitted(m), "classes_") for m in models.values()}) > 1:
        raise ValueError("Compare candidates from the same likelihood family.")
    rows = [
        dict(model=name, **information_criteria(m, X, y, method=method))
        for name, m in models.items()
    ]
    for key in ("aic", "aicc", "bic", "aic_edf"):
        best = min((row[key] for row in rows if row[key] is not None), default=None)
        for row in rows:
            row["delta_" + key] = None if row[key] is None else row[key] - best
    return rows
