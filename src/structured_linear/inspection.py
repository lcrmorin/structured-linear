"""Inspect fitted equations, segmentation and regularization paths."""

from collections import defaultdict
from copy import deepcopy

import numpy as np
from sklearn.base import clone
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.utils.validation import check_is_fitted

from ._alignment import _check_order
from ._category_fusion import _CategoryFusion
from ._fused import _FusedScorecard
from ._model_tools import _PenaltyTools
from ._pliable import _host_input, _PliableBase
from ._shared import _DataSharedLasso
from .models._categorical_pliable import _CategoricalPliable
from .models._factories import _AutoEstimator
from .models._grouped import GroupedModel


def _fitted(model):
    check_is_fitted(model)
    return model.estimator_ if isinstance(model, _AutoEstimator) else model


def _array(values):
    return np.asarray(_host_input(values))


def _nonzero(x):
    return int(np.count_nonzero(_array(x)))


def _memberships(model):
    if isinstance(model, _CategoryFusion):
        return dict(zip(model.segments_, _array(model.cluster_labels_).tolist()))
    if hasattr(model, "slope_maps_"):
        return deepcopy(model.slope_maps_)
    return dict(getattr(model, "category_map_", {}))


def summary(model):
    """Describe a fitted Structured Linear estimator without requiring data.

    The result includes family, task, input width, penalty, complexity and
    solver diagnostics. Complexity counts describe the fitted structure,
    not effective degrees of freedom. Arbitrary local estimators may have
    no convergence information.
    """
    fit = _fitted(model)
    if isinstance(fit, GroupedModel):
        family = "GroupedModel"
        complexity = dict(
            groups=len(fit.group_report_),
            local_models=len(fit.models_),
            pooled_groups=sum(row["fallback"] for row in fit.group_report_),
        )
    elif isinstance(fit, (_PliableBase, _CategoricalPliable)):
        family = "Pliable"
        complexity = dict(
            nonzero_main=_nonzero(fit.coef_),
            nonzero_interactions=_nonzero(fit.interaction_coef_),
        )
        if isinstance(fit, _CategoricalPliable):
            maps = getattr(fit, "slope_maps_", {})
            complexity.update(
                categories=len(fit.category_map_),
                groups_by_feature={
                    key: len(set(maps.get(key, fit.category_map_).values()))
                    for key in fit._keys
                },
            )
    elif isinstance(fit, _FusedScorecard):
        family = "FusedScorecard"
        complexity = dict(
            bins=sum(_array(v).size for v in fit.bin_levels_),
            bands=sum(1 + _nonzero(np.diff(_array(v))) for v in fit.bin_scores_),
        )
    elif isinstance(fit, _CategoryFusion):
        family = "CategoryFusion"
        complexity = dict(
            categories=len(fit.segments_),
            clusters=int(fit.n_clusters_),
            fusion_mode=fit.fusion_mode,
        )
    elif isinstance(fit, _DataSharedLasso):
        family = "DataSharedLasso"
        complexity = dict(
            segments=len(fit.segments_),
            nonzero_shared=_nonzero(fit.shared_coef_),
            nonzero_deviations=_nonzero(fit.segment_deviations_),
        )
    else:
        raise TypeError("Expected a fitted Structured Linear model.")
    return dict(
        family=family,
        task="classification" if hasattr(fit, "classes_") else "regression",
        n_features=int(fit.n_features_in_),
        alpha=float(fit.alpha) if hasattr(fit, "alpha") else None,
        complexity=complexity,
        convergence=deepcopy(getattr(fit, "convergence_report_", None)),
    )


def fit_path(model, X, y, alphas, sample_weight=None):
    """Return one independent fitted estimator per alpha in the supplied order.

    Fit on training data only. Repeated penalties produce separate clones.
    Every candidate learns its own transformations and groups. This function
    does not choose the penalty or change the supplied estimator.
    """
    if not isinstance(model, _PenaltyTools):
        raise TypeError("fit_path requires a Structured Linear penalty family.")
    alphas = tuple(alphas)
    if not alphas:
        raise ValueError("alphas must contain at least one value.")
    return [
        clone(model).set_params(alpha=a).fit(X, y, sample_weight=sample_weight)
        for a in alphas
    ]


def _coefficients(fit):
    """Yield (scope, feature, value) with intercepts denoted by None."""
    if isinstance(fit, _CategoricalPliable):
        terms = fit._term_names()
        for row in fit.effect_table():
            label = row["category"]
            yield label, None, row["intercept"]
            for term, value in zip(terms, row["slopes"]):
                yield label, term, value
    elif isinstance(fit, _PliableBase):
        names = getattr(fit, "feature_names_in_", range(fit.n_features_in_))
        yield None, None, _array(fit.intercept_).item()
        for name, value in zip(names, _array(fit.coef_)):
            yield None, name, value
        for i, weights in zip(
            _array(fit.predictor_indices_), _array(fit.interaction_coef_)
        ):
            for j, value in zip(_array(fit.modifier_indices_), weights):
                yield None, f"{names[i]} × {names[j]}", value
    elif isinstance(fit, _FusedScorecard):
        yield None, None, float(_array(fit.intercept_).item())
        for row in fit.score_table():
            yield row["bin"], row["feature"], row[fit._effect_name]
    elif isinstance(fit, (_CategoryFusion, _DataSharedLasso, GroupedModel)):
        if isinstance(fit, _DataSharedLasso):
            yield None, None, float(_array(fit.intercept_).item())
        for row in fit.effect_table():
            yield (
                row.get("segment", row.get("group")),
                row["feature"],
                row["coefficient"],
            )
    else:
        raise TypeError("Expected a fitted Structured Linear model.")


def path_table(path, X_valid=None, y_valid=None):
    """Inspect every fitted candidate, optionally scoring validation rows.

    Return summaries with settings, memberships and coefficient records. The
    validation loss is binary log loss or mean squared error. No rows
    are used to refit a candidate. Keep test data out of this function.
    """
    if (X_valid is None) != (y_valid is None):
        raise ValueError("Provide both X_valid and y_valid or neither.")
    if X_valid is not None:
        _check_order(X_valid, y_valid)
        y = _array(y_valid)
        if y.ndim != 1:
            raise ValueError("Supply one validation outcome per row as a vector.")
    rows = []
    for model in path:
        fit = _fitted(model)
        if not isinstance(fit, _PenaltyTools):
            raise TypeError("Expected fitted penalty models.")
        row = summary(fit)
        row["settings"] = deepcopy(fit.get_params(deep=False))
        row["memberships"] = _memberships(fit)
        row["coefficients"] = [
            dict(scope=scope, feature=name, coefficient=float(value))
            for scope, name, value in _coefficients(fit)
        ]
        if isinstance(fit, _FusedScorecard):
            row["bands"] = fit.score_table()
        if X_valid is not None:
            if row["task"] == "classification":
                classes = _array(fit.classes_)
                if not np.isin(y, classes).all():
                    raise ValueError("Validation labels must match classes_.")
                p = _array(fit.predict_proba(X_valid))[:, 1]
                row["validation_loss"] = float(
                    log_loss(y == classes[1], p, labels=[0, 1])
                )
            else:
                pred = _array(fit.predict(X_valid))
                row["validation_loss"] = float(mean_squared_error(y, pred))
        rows.append(row)
    if not rows:
        raise ValueError("Provide at least one fitted candidate.")
    return rows


def _axes(ax, n_rows):
    if ax is not None:
        return ax
    try:
        from matplotlib import pyplot as plt
    except ImportError as exc:
        raise ImportError("Install structured-linear[plot] to draw a chart.") from exc
    return plt.subplots(figsize=(7, max(3, 0.32 * n_rows + 1)), layout="constrained")[1]


def plot_coefficients(model, *, feature=None, ax=None):
    """Plot fitted terms by category, segment or bin on their model scale.

    Select an exact term from the coefficient records in path_table, or
    use "intercept" for baselines. Spline weights describe basis terms.
    Use plot_effect to see the implied change in prediction.
    """
    fit = _fitted(model)
    labels, values = [], []
    for scope, name, value in _coefficients(fit):
        term = "intercept" if name is None else name
        if feature is not None and term != feature:
            continue
        labels.append(str(term) if scope is None else f"{scope} · {term}")
        values.append(float(value))
    if not values:
        raise ValueError(f"No coefficients match feature {feature!r}.")
    ax = _axes(ax, len(values))
    ax.axvline(0, color="0.5", linewidth=0.8)
    ax.barh(
        range(len(values)),
        values,
        color=["#08796e" if value >= 0 else "#bd5421" for value in values],
    )
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.set_xlabel(
        "Fitted effect" if isinstance(fit, _FusedScorecard) else "Coefficient"
    )
    return ax


def _group_rows(fit, by):
    if isinstance(fit, _CategoricalPliable):
        return fit.group_table(by=by)
    if by is not None:
        raise ValueError("by selects a categorical Pliable grouping.")
    if isinstance(fit, GroupedModel):
        return fit.group_table()
    if hasattr(fit, "category_table"):
        rows = defaultdict(list)
        for row in fit.category_table():
            rows[row["group"]].append(row)
        return [
            dict(
                group=key,
                categories=[r["category"] for r in group],
                count=sum(r["count"] for r in group),
            )
            for key, group in rows.items()
        ]
    if isinstance(fit, _CategoryFusion):
        members = defaultdict(list)
        for category, group in _memberships(fit).items():
            members[group].append(category)
        return [
            dict(group=g, categories=labels, count=len(labels))
            for g, labels in members.items()
        ]
    raise TypeError(
        "Expected a grouper, GroupedModel, categorical Pliable or CategoryFusion."
    )


def _merge_report(fit, by):
    if by is not None:
        reports = getattr(fit, "slope_reports_", {})
        if isinstance(by, list) or by not in reports:
            raise ValueError("Choose a predictor with its own learned slope map.")
        return reports[by]
    grouper = getattr(fit, "grouper_", fit)
    return getattr(grouper, "grouping_report_", {})


def plot_groups(model, *, by=None, kind="size", ax=None):
    """Show memberships with training counts, or the costs of greedy merges.

    Pass a standalone grouper or fitted model. For categorical Pliable,
    by selects a predictor or a list of predictors for crossed sizes.
    Fusion bars count member categories because row counts are not stored.
    Cost bars after the selected partition are grey.
    """
    fit = _fitted(model)
    if kind == "cost":
        merges = _merge_report(fit, by).get("merges", [])
        if not merges:
            raise ValueError("No merge costs available for this grouping.")
        ax = _axes(ax, 0)
        steps = np.arange(1, len(merges) + 1)
        ax.bar(
            steps,
            [m["cost"] for m in merges],
            color=[
                "#08796e" if m["in_selected_partition"] else "#bdcbd3" for m in merges
            ],
        )
        if len(steps) <= 20:
            ax.set_xticks(steps)
        ax.set(xlabel="Merge step", ylabel="Merge cost")
        return ax
    if kind != "size":
        raise ValueError("kind must be 'size' or 'cost'.")
    rows = _group_rows(fit, by)
    ax = _axes(ax, len(rows))
    labels = [f"{r['group']} · {', '.join(map(str, r['categories']))}" for r in rows]
    ax.barh(range(len(rows)), [r["count"] for r in rows], color="#08796e")
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlabel(
        "Member categories" if isinstance(fit, _CategoryFusion) else "Training rows"
    )
    return ax
