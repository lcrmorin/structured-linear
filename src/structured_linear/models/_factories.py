"""One entry point per structured model family."""

from copy import copy

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from .._category_fusion import CategoryFusionClassifier, CategoryFusionRegressor
from .._fused import FusedScorecardClassifier, FusedScorecardRegressor
from .._pliable import PliableClassifier, PliableRegressor, _host_input
from .._shared import DataSharedLassoClassifier, DataSharedLassoRegressor
from .._model_tools import _PenaltyTools
from .._target import infer_task, validate_task
from .._validation import _normalized_weights
from ._categorical_pliable import _CategoricalClassifier, _CategoricalRegressor


def _fitted_method(name):
    def supported(estimator):
        return hasattr(getattr(estimator, "estimator_", None), name)

    return supported


def _same_parameter(left, right):
    if left is right:
        return True
    if isinstance(left, BaseEstimator) and type(left) is type(right):
        a, b = left.get_params(deep=False), right.get_params(deep=False)
        return a.keys() == b.keys() and all(_same_parameter(a[k], b[k]) for k in a)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_parameter(left[k], right[k]) for k in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            _same_parameter(x, y) for x, y in zip(left, right)
        )
    try:
        return np.array_equal(left, right)
    except (TypeError, ValueError):
        return False


class _AutoEstimator(_PenaltyTools, BaseEstimator):
    """Select a concrete estimator from the target supplied to fit."""

    def __init__(self, regressor, classifier):
        self.regressor = regressor
        self.classifier = classifier

    def get_params(self, deep=True):
        params = super().get_params(deep=deep)
        if deep:
            regression = self.regressor.get_params(deep=True)
            classification = self.classifier.get_params(deep=True)
            params.update(
                (name, value)
                for name, value in regression.items()
                if name in classification
                and _same_parameter(value, classification[name])
            )
        return params

    def set_params(self, **params):
        regression = params.get("regressor", self.regressor).get_params(deep=True)
        classification = params.get("classifier", self.classifier).get_params(
            deep=True
        )
        for name in regression.keys() & classification.keys() & params.keys():
            if f"regressor__{name}" in params or f"classifier__{name}" in params:
                raise ValueError(
                    f"Set either {name!r} or its task-specific parameter, not both."
                )
            value = params.pop(name)
            params[f"regressor__{name}"] = value
            params[f"classifier__{name}"] = value
        return super().set_params(**params)

    def __sklearn_tags__(self):
        if hasattr(self, "estimator_"):
            return get_tags(self.estimator_)
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags

    def fit(self, X, y, sample_weight=None):
        target = np.asarray(_host_input(y))
        if sample_weight is not None and target.ndim:
            weights = _normalized_weights(_host_input(sample_weight), len(target))
            target = target[weights > 0]
        task = infer_task(target)
        template = self.classifier if task == "classification" else self.regressor
        previous = getattr(self, "estimator_", None)
        model = clone(template)
        if getattr(template, "warm_start", False) and type(previous) is type(template):
            # The numeric estimator checks the layout, classes and device before
            # reusing coefficients. Keep the last successful fit intact on error.
            model = copy(previous).set_params(**model.get_params(deep=False))
        model.fit(X, y, sample_weight=sample_weight)
        self.estimator_ = model
        self.task_ = task
        self.n_features_in_ = model.n_features_in_
        if hasattr(model, "feature_names_in_"):
            self.feature_names_in_ = model.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    @property
    def classes_(self):
        return self.estimator_.classes_

    def predict(self, X):
        check_is_fitted(self)
        return self.estimator_.predict(X)

    def score(self, X, y, sample_weight=None):
        check_is_fitted(self)
        return self.estimator_.score(X, y, sample_weight=sample_weight)

    @available_if(_fitted_method("effect_table"))
    def effect_table(self):
        return self.estimator_.effect_table()

    @available_if(_fitted_method("score_table"))
    def score_table(self):
        return self.estimator_.score_table()

    @available_if(_fitted_method("group_table"))
    def group_table(self, *, by=None, categories=None, entity_ids=None):
        return self.estimator_.group_table(
            by=by, categories=categories, entity_ids=entity_ids
        )

    @available_if(_fitted_method("performance_table"))
    def performance_table(self, X, y, *, by=None, entity_ids=None):
        return self.estimator_.performance_table(X, y, by=by, entity_ids=entity_ids)

    @available_if(_fitted_method("stability_report"))
    def stability_report(self, X, y, *, by=None, n_resamples=100, random_state=None,
                         groups=None, sample_weight=None):
        return self.estimator_.stability_report(
            X, y, by=by, n_resamples=n_resamples, random_state=random_state,
            groups=groups, sample_weight=sample_weight,
        )

    @property
    def convergence_report_(self):
        return self.estimator_.convergence_report_

    @property
    def category_map_(self):
        return self.estimator_.category_map_

    @property
    def grouper_(self):
        return self.estimator_.grouper_

    @property
    def slope_maps_(self):
        return self.estimator_.slope_maps_

    @property
    def slope_reports_(self):
        return self.estimator_.slope_reports_

    @property
    def splines_(self):
        return self.estimator_.splines_

    @available_if(_fitted_method("formula"))
    def formula(self, category, *, precision=6):
        return self.estimator_.formula(category, precision=precision)

    @available_if(_fitted_method("effect_curve"))
    def effect_curve(self, feature, values=None):
        return self.estimator_.effect_curve(feature, values)

    @available_if(_fitted_method("plot_effect"))
    def plot_effect(self, feature, values=None, *, ax=None, group_labels=None,
                    show_support=False):
        """Plot fitted effects with optional legend labels keyed by group ID."""
        return self.estimator_.plot_effect(
            feature, values, ax=ax, group_labels=group_labels, show_support=show_support
        )

    def predict_contributions(self, X):
        check_is_fitted(self)
        return self.estimator_.predict_contributions(X)

    @available_if(_fitted_method("predict_proba"))
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @available_if(_fitted_method("decision_function"))
    def decision_function(self, X):
        return self.estimator_.decision_function(X)


def _for_task(task, regressor, classifier, parameters):
    validate_task(task)
    if task == "auto":
        return _AutoEstimator(regressor(**parameters), classifier(**parameters))
    return (regressor if task == "regression" else classifier)(**parameters)


def Pliable(*, task="auto", category_feature=None, grouper=None, slope_groups=None,
            splines=None, **parameters):
    """Create a pliable-lasso estimator with modifier-dependent slopes.

    Use modifier_features for numeric modifiers. For one nominal modifier,
    pass category_feature as a column index or name. A supplied grouper is
    cloned and fitted inside each training fold. Choose intercepts="group"
    (default), "category" or "shared" independently of the slope groups.
    Alternatively, set slope_groups to a mapping from predictor names or
    original input indices to group counts, JointGroups or ConsensusGroups.
    JointGroups weights the effects of several predictors in one map and
    optionally limits their pairwise differences within groups.
    ConsensusGroups learns a partition from repeated category-stratified
    training samples. A tuple key learns one map for
    a block of predictors. Omitted predictors and counts of one share a slope.
    Without a grouper, "group" and "category" retain the original intercepts.
    Pass splines as a mapping from original numeric predictors to Spline
    instances. Each entire basis shares its predictor's slope map. Missing
    indicators stay common. Inspect fitted bases with splines_, format a
    category with formula(category), or use effect_curve(feature) and
    plot_effect(feature) for the corresponding centered effects.
    Optional intercept_penalty shrinks level offsets toward the common
    intercept. Set handle_unknown="shared" for the shared equation on unseen
    categories. Categorical fits use CPU arrays and accept alpha, l1_ratio,
    max_iter and tol. Numeric fits preserve the original Array API support.
    """
    if splines is not None and category_feature is None and grouper is None:
        raise ValueError("splines requires category_feature.")
    if slope_groups is not None and category_feature is None and grouper is None:
        raise ValueError("slope_groups requires category_feature.")
    if category_feature is not None or grouper is not None:
        if parameters.pop("modifier_features", None) is not None:
            raise ValueError("Choose either category_feature or numeric modifier_features.")
        if category_feature is None:
            category_feature = grouper.category_feature
        parameters.update(category_feature=category_feature, grouper=grouper,
                          slope_groups=slope_groups, splines=splines)
        return _for_task(task, _CategoricalRegressor, _CategoricalClassifier, parameters)
    return _for_task(task, PliableRegressor, PliableClassifier, parameters)


def FusedScorecard(*, task="auto", **parameters):
    """Create a scorecard estimator with fusion across ordered bins."""
    return _for_task(
        task, FusedScorecardRegressor, FusedScorecardClassifier, parameters
    )


def DataSharedLasso(*, task="auto", **parameters):
    """Create an estimator with shared slopes and sparse segment deviations."""
    return _for_task(
        task, DataSharedLassoRegressor, DataSharedLassoClassifier, parameters
    )


def CategoryFusion(*, task="auto", **parameters):
    """Create an estimator that fuses effects across unordered categories."""
    return _for_task(
        task, CategoryFusionRegressor, CategoryFusionClassifier, parameters
    )


pliable = Pliable
fused_scorecard = FusedScorecard
data_shared_lasso = DataSharedLasso
category_fusion = CategoryFusion
