"""Fit and route independent estimators on original or learned categories."""

from copy import copy, deepcopy

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted, validate_data

from .._alignment import _check_order
from .._model_tools import _ModelTools
from .._target import infer_task
from .._validation import _binary_target
from ..groupers._validation import validate_positive_integer
from ._factories import _AutoEstimator
from ._routing import (
    _column,
    _count_entities,
    _fit_grouper,
    _indices,
    _performance,
    _split,
)


class GroupedModel(_ModelTools, MetaEstimatorMixin, BaseEstimator):
    """Fit one independent regressor or binary classifier per category group.

    Parameters
    ----------
    estimator : estimator
        A cloneable scikit-learn regressor or binary classifier. Each clone
        receives the remaining numeric columns in input order.
    group_feature : int or str, default=-1
        Index (including negative indices) or DataFrame name of the category.
    grouper : transformer, default=None
        A Structured Linear grouper fitted inside each fit. Its category
        column is set from group_feature. None uses the labels as group IDs.
        Every group gets an entire equation, even when the map was learned
        from slopes alone.
    fallback : {"pooled", "error"}, default="pooled"
        Use a clone fitted on all rows for under-supported groups and unseen
        labels, or reject them. This policy controls routing independently of
        the grouper's transform options. Model fit failures always propagate.
    min_samples : int, default=1
        Minimum training rows for an independent fit.
    min_events, min_non_events : int, default=1
        Positive minimum counts of classes_[1] and classes_[0] respectively,
        checked after merging for binary classification.

    Attributes
    ----------
    category_map_ : dict
        Original labels mapped to training group IDs.
    grouper_ : estimator or None
        Fitted clone of the supplied grouper.
    models_ : dict
        Independent estimators keyed by supported group ID.
    pooled_model_ : estimator or None
        Fallback estimator, or None under the error policy.
    group_report_ : list of dict
        Training support, membership and fallback decisions by group.
    """

    def __init__(
        self,
        estimator,
        *,
        group_feature=-1,
        grouper=None,
        fallback="pooled",
        min_samples=1,
        min_events=1,
        min_non_events=1,
    ):
        self.estimator = estimator
        self.group_feature = group_feature
        self.grouper = grouper
        self.fallback = fallback
        self.min_samples = min_samples
        self.min_events = min_events
        self.min_non_events = min_non_events

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        child = get_tags(getattr(self, "estimator_", self.estimator))
        tags.estimator_type = child.estimator_type
        tags.classifier_tags = copy(child.classifier_tags)
        if tags.classifier_tags is not None:
            tags.classifier_tags.multi_class = False
        tags.regressor_tags = child.regressor_tags
        tags.target_tags.required = True
        tags.input_tags.string = True
        return tags

    def fit(self, X, y):
        """Learn the map, check group support and fit the independent models."""
        for name in ("min_samples", "min_events", "min_non_events"):
            validate_positive_integer(getattr(self, name), name)
        if self.fallback not in ("pooled", "error"):
            raise ValueError("fallback must be 'pooled' or 'error'.")

        # Keep a failed refit from changing the previous fitted input schema.
        schema = copy(self)
        X, y = validate_data(schema, X, y, dtype=object, ensure_min_features=2)
        names = list(getattr(schema, "feature_names_in_", ()))
        column = _column(self.group_feature, names, X.shape[1])
        predictors, labels = _split(X, column)
        template = self.estimator
        if isinstance(template, _AutoEstimator):
            # A local regression group can contain only two distinct outcomes.
            # Resolve the family once on the complete training target.
            template = (
                template.classifier
                if infer_task(y) == "classification"
                else template.regressor
            )
        kind = get_tags(template).estimator_type
        if kind == "classifier":
            classes, codes = _binary_target(y)
        elif kind == "regressor":
            y = np.asarray(y, dtype=float)
            if not np.isfinite(y).all():
                raise ValueError("A regression target must be finite.")
            classes = None
        else:
            raise TypeError("estimator must be a scikit-learn regressor or classifier.")

        task = "regression" if classes is None else "classification"
        grouper = _fit_grouper(self.grouper, X, y, column, task)
        mapping = (
            {label: label for label in labels}
            if grouper is None
            else dict(grouper.category_map_)
        )

        members = {}
        for label, group in mapping.items():
            members.setdefault(group, []).append(label)
        models, report = {}, []
        for group, rows in _indices(mapping[label] for label in labels).items():
            events = non_events = None
            reason = None
            if len(rows) < self.min_samples:
                reason = "min_samples"
            if classes is not None:
                events = int(codes[rows].sum())
                non_events = len(rows) - events
                if events < self.min_events:
                    reason = reason or "min_events"
                if non_events < self.min_non_events:
                    reason = reason or "min_non_events"
            if reason is None:
                models[group] = clone(template).fit(predictors[rows], y[rows])
            elif self.fallback == "error":
                raise ValueError(f"Group {group!r} does not meet {reason}.")
            report.append(
                dict(
                    group=group,
                    categories=members[group],
                    count=len(rows),
                    events=events,
                    non_events=non_events,
                    reason=reason,
                    fallback=reason is not None,
                )
            )

        pooled = None
        if self.fallback == "pooled":
            pooled = clone(template).fit(predictors, y)
        self.n_features_in_ = schema.n_features_in_
        if names:
            self.feature_names_in_ = schema.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        if classes is not None:
            self.classes_ = classes
        elif hasattr(self, "classes_"):
            del self.classes_
        self.task_ = task
        self.group_feature_ = column
        self.grouper_ = grouper
        self.category_map_ = mapping
        self.group_report_ = report
        self.models_ = models
        self.pooled_model_ = pooled
        self.estimator_ = next(iter(models.values()), pooled)
        return self

    def _routes(self, X):
        check_is_fitted(self, "models_")
        X = validate_data(self, X, reset=False, dtype=object)
        predictors, labels = _split(X, self.group_feature_)
        groups = []
        for label in labels:
            group = self.category_map_.get(label)
            if group is None and self.pooled_model_ is None:
                raise ValueError(f"Unknown category {label!r}.")
            groups.append(group)
        return predictors, _indices(groups)

    def predict_groups(self, X):
        """Return the chosen local model ID per row, or None for pooled rows."""
        predictors, routes = self._routes(X)
        result = np.full(len(predictors), None, dtype=object)
        for group, rows in routes.items():
            if group in self.models_:
                result[rows] = group
        return result

    def _apply(self, predictors, routes, *, probability=False):
        if probability:
            result = np.empty((len(predictors), 2))
        else:
            dtype = self.classes_.dtype if self.task_ == "classification" else float
            result = np.empty(len(predictors), dtype=dtype)
        for group, rows in routes.items():
            model = self.models_.get(group, self.pooled_model_)
            if probability:
                values = np.asarray(model.predict_proba(predictors[rows]))
                if model.classes_[0] != self.classes_[0]:
                    values = values[:, ::-1]
                result[rows] = values
            else:
                result[rows] = model.predict(predictors[rows])
        return result

    def predict(self, X):
        """Predict in input order using each row's local or pooled model."""
        return self._apply(*self._routes(X))

    @available_if(
        lambda self: hasattr(
            getattr(self, "estimator_", self.estimator), "predict_proba"
        )
    )
    def predict_proba(self, X):
        """Return binary probabilities with columns aligned to classes_."""
        return self._apply(*self._routes(X), probability=True)

    def score(self, X, y, sample_weight=None):
        """Return classification accuracy or regression R² on the supplied data."""
        predicted = self.predict(X)
        metric = accuracy_score if self.task_ == "classification" else r2_score
        return metric(y, predicted, sample_weight=sample_weight)

    def group_table(self, *, categories=None, entity_ids=None):
        """Return training support and fallback decisions.

        Supply both training categories and entity_ids to count entities per group.
        """
        check_is_fitted(self, "group_report_")
        return _count_entities(
            deepcopy(self.group_report_), self.category_map_, categories, entity_ids
        )

    def effect_table(self):
        """Return coefficients of simple linear estimators, with None for intercepts."""
        check_is_fitted(self, "models_")
        names = getattr(self, "feature_names_in_", range(self.n_features_in_))
        features = [name for i, name in enumerate(names) if i != self.group_feature_]
        result = []
        for row in self.group_report_:
            group = row["group"]
            model = self.models_.get(group, self.pooled_model_)
            coef = np.asarray(getattr(model, "coef_", []))
            intercept = np.asarray(getattr(model, "intercept_", []))
            if (
                coef.size != len(features)
                or intercept.size != 1
                or np.size(getattr(model, "interaction_coef_", []))
            ):
                raise TypeError(
                    "effect_table requires a single linear equation per group."
                )
            values = np.r_[intercept.ravel(), coef.ravel()]
            if self.task_ == "classification" and model.classes_[0] != self.classes_[0]:
                values = -values
            for name, value in zip([None, *features], values):
                result.append(
                    dict(
                        group=group,
                        fallback=row["fallback"],
                        feature=name,
                        coefficient=float(value),
                    )
                )
        return result

    def performance_table(self, X, y, *, entity_ids=None):
        """Evaluate supplied outcomes by mapped group. Unknowns share a None row.

        Return RMSE and MAE for regression, or accuracy and, where available,
        event probability diagnostics for classification. AUC is None for a
        group containing just one outcome class.
        """
        _check_order(X, y, entity_ids)
        predictors, routes = self._routes(X)
        pred = self._apply(predictors, routes)
        prob = (
            self._apply(predictors, routes, probability=True)[:, 1]
            if hasattr(self, "predict_proba")
            else None
        )
        return _performance(
            y, pred, prob, getattr(self, "classes_", None), routes, self.models_, entity_ids
        )
