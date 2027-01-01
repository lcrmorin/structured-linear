"""Logistic separation on the same conditional designs as information criteria."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from structured_linear import (
    CategoryFusion,
    DataSharedLasso,
    FusedScorecard,
    GroupedModel,
    Pliable,
    Spline,
    separation_diagnostics,
)


@pytest.mark.parametrize("spline", [False, True])
def test_missing_flag_reports_training_rows_without_mutating_fit(spline):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {"autonomy": rng.normal(size=120), "section": np.repeat(list("ABCD"), 30)}
    )
    X.loc[:10, "autonomy"] = np.nan
    y = np.where(np.arange(120) % 3 == 0, "yes", "no")
    y[:11] = "no"
    if not spline:
        X["autonomy_missing"] = X.autonomy.isna().astype(float)
        X = X.fillna(0.0)
    model = Pliable(
        category_feature="section",
        intercepts="category",
        splines={"autonomy": Spline()} if spline else None,
        slope_groups={"autonomy": 2},
        alpha=0.1,
    ).fit(X, y)
    before = model.predict_proba(X)
    d = separation_diagnostics(model, X, y)
    assert d["status"] == "quasi" and d["positive_label"] == "yes"
    assert d["n_obs"] == len(X) and d["events"] == (y == "yes").sum()
    (flag,) = [t for t in d["terms"] if t["term"] == "autonomy_missing"]
    assert (
        flag["support"] == 11
        and flag["events"] == 0
        and flag["direction"] == "negative"
    )
    assert flag["threshold"] == 0 and flag["status"] == "quasi"
    assert "autonomy_missing" in model.information_criteria(X, y)["warnings"][-1]
    np.testing.assert_array_equal(before, model.predict_proba(X))
    json.dumps(d, allow_nan=False)


def test_pure_category_and_zero_information_column():
    X = pd.DataFrame({"value": [0.0] * 20, "section": np.repeat(["a", "b"], 10)})
    y = np.r_[np.ones(10), np.arange(10) % 2]
    m = Pliable(
        category_feature="section", intercepts="category", intercept_penalty=0.01
    ).fit(X, y)
    d = separation_diagnostics(m, X, y)
    assert d["status"] == "quasi"
    flag = next(t for t in d["terms"] if t["term"] == "section=a")
    assert flag["support"] == flag["events"] == 10
    assert flag["direction"] == "positive"
    assert not any("value" in t["term"] for t in d["terms"])


def test_intercept_and_binary_labels():
    X = np.array([[10], [20], [30], [40]])
    y = np.array([0, 0, 1, 1])
    fit = Pliable().fit(X, y)
    d = separation_diagnostics(fit, X, y)
    assert d["status"] == "complete"
    (t,) = d["terms"]
    assert t["threshold"] == 25 and t["support"] == 4 and t["events"] == 2
    no_intercept = Pliable(fit_intercept=False).fit(X, y)
    assert separation_diagnostics(no_intercept, X, y)["status"] == "overlap"


@pytest.mark.parametrize("ties", [True, False])
def test_separating_combination_without_univariate_predictor(ties):
    # x0 + x1 separates except for the optional duplicates at (0,0).
    X = [[-3, 1], [1, -3], [3, -1], [-1, 3]]
    y = [0, 0, 1, 1]
    if ties:
        X.extend([[0, 0], [0, 0]])
        y.extend([1, 0])
    X, y = np.asarray(X), np.asarray(y)
    d = separation_diagnostics(Pliable().fit(X, y), X, y)
    assert d["status"] == ("quasi" if ties else "complete")
    assert d["terms"] == [] and "combination" in d["warnings"][-1]


def test_two_weak_columns_can_jointly_separate_strictly():
    X = np.array([[-1, 0], [0, -1], [0, 1], [1, 0]])
    y = np.array([0, 0, 1, 1])
    d = separation_diagnostics(Pliable().fit(X, y), X, y)
    assert d["status"] == "complete"
    assert [t["status"] for t in d["terms"]] == ["quasi", "quasi"]


@pytest.mark.parametrize(
    "template",
    [
        GroupedModel(LogisticRegression()),
        Pliable(modifier_features=[1]),
        CategoryFusion(alpha=0.1, fusion_mode="slopes"),
        CategoryFusion(alpha=0.1, fusion_mode="intercepts"),
        CategoryFusion(alpha=0.1),
        DataSharedLasso(alpha=0.01),
        FusedScorecard(alpha=0.01),
    ],
)
def test_binary_design_overlap_across_families(template):
    # Duplicate each feature vector with both responses.
    X = np.repeat([[i, j] for i in [0, 1, 2] for j in [0, 1]], 4, axis=0)
    y = np.tile([0, 1, 1, 0], 6)
    y[0] = 1
    d = separation_diagnostics(template.fit(X, y), X, y)
    assert d["terms"] == [] and d["status"] == "overlap"


def test_invalid_inputs_and_uncertainty(monkeypatch):
    X = np.arange(12.0).reshape(-1, 1)
    y = np.arange(12) % 2
    with pytest.raises(ValueError, match="binary classifier"):
        separation_diagnostics(Pliable(task="regression").fit(X, y), X, y)
    model = Pliable().fit(X, y)
    with pytest.raises(ValueError, match="training rows"):
        separation_diagnostics(model, X[:-1], y[:-1])
    monkeypatch.setattr(
        "structured_linear._separation._margin_certificate", lambda a, b: "inconclusive"
    )
    d = separation_diagnostics(model, X, y)
    assert d["status"] == "inconclusive" and d["warnings"]
