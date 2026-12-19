import numpy as np
import pytest
from sklearn.base import clone, is_classifier, is_regressor

from structured_linear import (
    category_fusion,
    data_shared_lasso,
    fused_scorecard,
    pliable,
)
from structured_linear.export import to_dict


@pytest.mark.parametrize(
    "factory", [pliable, fused_scorecard, data_shared_lasso, category_fusion]
)
def test_one_entry_point_detects_task_and_matches_explicit_estimator(factory):
    X = [[0, 0], [1, 0], [0, 1], [1, 1]] * 3
    continuous = [0.1, 0.8, 1.1, 2.7] * 3
    binary = [
        "no",
        "yes",
        "yes",
        "no",
        "yes",
        "no",
        "yes",
        "yes",
        "no",
        "no",
        "no",
        "yes",
    ]

    auto = clone(factory(alpha=0.1))
    for task, y, is_task in [
        ("classification", binary, is_classifier),
        ("regression", continuous, is_regressor),
    ]:
        concrete = factory(task=task, alpha=0.1).fit(X, y)
        assert is_task(factory(task=task))
        assert auto.fit(X, y) is auto
        assert auto.task_ == task and is_task(auto)
        np.testing.assert_array_equal(auto.predict(X), concrete.predict(X))
        assert to_dict(auto) == to_dict(concrete)
        if task == "classification":
            np.testing.assert_allclose(auto.predict_proba(X), concrete.predict_proba(X))
        else:
            assert not hasattr(auto, "predict_proba")
            assert not hasattr(auto, "classes_")


def test_numeric_target_policy_and_explicit_override():
    X = [[0], [1], [2], [3]]
    assert pliable().fit(X, [1, 1, 1, 1]).task_ == "regression"
    assert pliable().fit(X, [1, 2, 3, 4]).task_ == "regression"
    assert is_regressor(pliable(task="regression").fit(X, [0, 1, 0, 1]))
    with pytest.raises(ValueError, match="Cannot infer"):
        pliable().fit(X, ["a", "b", "c", "a"])
    with pytest.raises(ValueError, match="task must be"):
        pliable(task="multiclass")


def test_primary_pascal_case_names_preserve_existing_imports():
    import structured_linear as sl
    from structured_linear import groupers, models

    for canonical, alias in (
        ("Pliable", "pliable"),
        ("FusedScorecard", "fused_scorecard"),
        ("DataSharedLasso", "data_shared_lasso"),
        ("CategoryFusion", "category_fusion"),
    ):
        assert (
            getattr(sl, canonical) is getattr(sl, alias) is getattr(models, canonical)
        )
    assert sl.GaussianCategoryGrouper is groupers.GaussianCategoryGrouper
    assert sl.ResponseProfileGrouper is groupers.ResponseProfileGrouper


def test_automatic_estimator_tunes_shared_parameters_in_a_pipeline():
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.arange(12.0).reshape(-1, 1)
    y = X[:, 0] * 0.75
    model = pliable(alpha=0.1)
    assert model.get_params()["alpha"] == 0.1
    assert "alpha" not in model.get_params(deep=False)
    grid = GridSearchCV(
        make_pipeline(StandardScaler(), model),
        {"_autoestimator__alpha": [0.01, 0.2]},
        cv=3,
        scoring="neg_mean_squared_error",
    ).fit(X, y)
    selected = grid.best_estimator_[-1]
    alpha = grid.best_params_["_autoestimator__alpha"]
    assert selected.get_params()["alpha"] == alpha
    assert selected.regressor.alpha == selected.classifier.alpha == alpha
    assert selected.estimator_.alpha == alpha
    assert clone(selected).get_params()["alpha"] == alpha
    with pytest.raises(ValueError, match="task-specific parameter"):
        model.set_params(alpha=0.2, classifier__alpha=0.3)
    assert model.get_params()["alpha"] == 0.1
