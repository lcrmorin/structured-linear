"""One entry point per structured model family."""

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from .._category_fusion import CategoryFusionClassifier, CategoryFusionRegressor
from .._fused import FusedScorecardClassifier, FusedScorecardRegressor
from .._pliable import PliableClassifier, PliableRegressor, _host_input
from .._shared import DataSharedLassoClassifier, DataSharedLassoRegressor
from .._target import infer_task, validate_task


def _fitted_method(name):
    def supported(estimator):
        return hasattr(getattr(estimator, "estimator_", None), name)

    return supported


def _same_parameter(left, right):
    if left is right:
        return True
    if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            _same_parameter(x, y) for x, y in zip(left, right)
        )
    try:
        return np.array_equal(left, right)
    except (TypeError, ValueError):
        return False


class _AutoEstimator(BaseEstimator):
    """Select a concrete estimator from the target supplied to fit."""

    def __init__(self, regressor, classifier):
        self.regressor = regressor
        self.classifier = classifier

    def get_params(self, deep=True):
        params = super().get_params(deep=deep)
        if deep:
            regression = self.regressor.get_params(deep=False)
            classification = self.classifier.get_params(deep=False)
            params.update(
                (name, value)
                for name, value in regression.items()
                if name in classification
                and _same_parameter(value, classification[name])
            )
        return params

    def set_params(self, **params):
        regression = params.get("regressor", self.regressor).get_params(deep=False)
        classification = params.get("classifier", self.classifier).get_params(
            deep=False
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
        task = infer_task(target)
        template = self.classifier if task == "classification" else self.regressor
        model = clone(template).fit(X, y, sample_weight=sample_weight)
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


def Pliable(*, task="auto", **parameters):
    """Create a pliable-lasso estimator with modifier-dependent slopes."""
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
