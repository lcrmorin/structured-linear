"""Joint bins are learned on the training rows and reused as nominal IDs."""

import json

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from structured_linear import MultivariateBinner


def _replay(X, rows):
    # Compare as float64 after the input-only float32 conversion. Comparing
    # directly with a float32 array can also round the threshold.
    values = np.asarray(X, dtype=np.float32).astype(float)
    matches = []
    for row in rows:
        mask = np.ones(len(values), dtype=bool)
        for condition in row["conditions"]:
            x = values[:, condition["index"]]
            op = {"<=": np.less_equal, ">": np.greater}[condition["operator"]]
            mask &= op(x, condition["threshold"])
        matches.append(mask)
    np.testing.assert_array_equal(np.sum(matches, axis=0), np.ones(len(values)))
    return np.argmax(matches, axis=0)


def test_rules_replay_joint_bins_and_event_rates():
    X = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], 10, axis=0)
    y = np.array([["yes"] * k + ["no"] * (10 - k) for k in (0, 3, 5, 9)]).ravel()
    model = MultivariateBinner().fit(X, y)
    assert model.task_ == "classification"
    assert model.classes_.tolist() == ["no", "yes"]
    assert model.n_bins_ == 4
    ids = model.transform(X)
    assert ids.shape == (len(y), 1) and ids.dtype.kind == "i"
    rows = json.loads(json.dumps(model.bin_table(), allow_nan=False))
    assert [row["bin"] for row in rows] == list(range(4))
    assert {c["feature"] for row in rows for c in row["conditions"]} == {"x0", "x1"}
    np.testing.assert_array_equal(ids[:, 0], _replay(X, rows))
    for row in rows:
        mask = ids[:, 0] == row["bin"]
        assert row["count"] == mask.sum() == 10
        assert row["fraction"] == pytest.approx(mask.mean())
        assert row["event_rate"] == pytest.approx(np.mean(y[mask] == "yes"))
        assert "mean_target" not in row
    rows[0]["conditions"].clear()
    assert model.bin_table() == clone(model).fit(X, y).bin_table()


def test_threshold_rounding_and_new_values():
    X = [[0, 1], [1, 1], [0, 1], [1, 1]]
    model = MultivariateBinner(max_bins=2).fit(X, [0, 1, 0, 1])
    rows = model.bin_table()
    assert [r["rule"] for r in rows] == ["x0 <= 0.5", "x0 > 0.5"]
    above64 = np.nextafter(0.5, 1.0)
    above32 = np.nextafter(np.float32(0.5), np.float32(1.0))
    probe = [[-200, 1], [0.5, 1], [above64, 1], [above32, 1], [200, 1]]
    expected = [0, 0, 0, 1, 1]
    np.testing.assert_array_equal(model.transform(probe)[:, 0], expected)
    np.testing.assert_array_equal(_replay(probe, rows), expected)


@pytest.mark.parametrize("minimum", [7, 0.211])
def test_regression_constraints_and_exact_thresholds(minimum):
    x = np.linspace(-1.0, 2.0, 30)
    X = np.column_stack((x, np.cos(x)))
    y = x**2 + x
    model = MultivariateBinner(max_bins=3, min_samples_leaf=minimum).fit(X, y)
    assert model.task_ == "regression" and not hasattr(model, "classes_")
    rows = model.bin_table()
    assert model.n_bins_ == len(rows) == 3
    ids = model.transform(X)[:, 0]
    np.testing.assert_array_equal(_replay(X, rows), ids)
    for row in rows:
        assert row["count"] >= 7
        assert row["mean_target"] == pytest.approx(y[ids == row["bin"]].mean())
        assert "event_rate" not in row
        for c in row["conditions"]:
            assert c["threshold"] in model.tree_.tree_.threshold


def test_single_leaf_and_refit_with_task_override():
    X = np.ones((4, 2))
    y = [2, 2, 4, 4]
    model = MultivariateBinner().fit(X, y)
    assert model.classes_.tolist() == [2, 4]
    model.set_params(task="regression").fit(X, y)
    assert not hasattr(model, "classes_")
    assert model.bin_table() == [
        {
            "bin": 0,
            "rule": "all rows",
            "conditions": [],
            "count": 4,
            "fraction": 1.0,
            "mean_target": 3.0,
        }
    ]
    np.testing.assert_array_equal(model.transform([[42, 0]]), [[0]])


def test_pipeline_clones_fit_only_training_rows():
    X = np.arange(60, dtype=float).reshape(-1, 2)
    y = np.sin(X[:, 0])
    template = MultivariateBinner(max_bins=3, min_samples_leaf=2)
    pipeline = make_pipeline(template, OneHotEncoder(), LinearRegression())
    cv = KFold(3, shuffle=True, random_state=10)
    fits = cross_validate(
        pipeline, X, y, cv=cv, return_estimator=True, error_score="raise"
    )
    for fitted, (train, test) in zip(fits["estimator"], cv.split(X)):
        joint = fitted[0]
        assert sum(row["count"] for row in joint.bin_table()) == len(train)
        assert joint.bin_table() == clone(template).fit(X[train], y[train]).bin_table()
        assert np.isfinite(fitted.predict(X[test])).all()
    assert not hasattr(template, "tree_")


def test_feature_names_and_index_validation():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"first": [1, 2, 3, 4], "second": [0, 0, 0, 0]})
    y = pd.Series(["a", "a", "b", "b"])
    model = MultivariateBinner().set_output(transform="pandas")
    result = model.fit_transform(X, y)
    assert result.index.equals(X.index) and result.columns.tolist() == ["bin"]
    assert model.get_feature_names_out(X.columns).tolist() == ["bin"]
    assert model.bin_table()[0]["rule"] == "first <= 2.5"
    with pytest.raises(ValueError, match="order"):
        model.fit(X, y[::-1])
    with pytest.raises(ValueError, match="unique"):
        model.fit(X.set_axis(["x", "x"], axis=1), y)
    with pytest.raises(ValueError, match="feature names"):
        model.transform(X.iloc[:, ::-1])
    with pytest.raises(ValueError, match="input_features"):
        model.get_feature_names_out(["wrong", "order"])
    with pytest.raises(ValueError, match="input_features"):
        model.get_feature_names_out(["first"])
    model.fit(X.to_numpy(), y)
    assert not hasattr(model, "feature_names_in_")


def test_requires_finite_dense_inputs_and_keeps_old_fit_on_error():
    model = MultivariateBinner()
    X = np.eye(4)
    for method in (
        model.bin_table,
        model.get_feature_names_out,
        lambda: model.transform(X),
    ):
        with pytest.raises(NotFittedError):
            method()
    y = [1, 1, 0, 0]
    model.fit(X, y)
    before = model.bin_table()
    for bad in (X[:, :1], X * np.nan, np.full_like(X, np.inf), csr_matrix(X)):
        with pytest.raises((TypeError, ValueError)):
            model.fit(bad, y)
        with pytest.raises((TypeError, ValueError)):
            model.transform(bad)
    for bad_y in (["yes", "yes", "yes", np.nan], [1, 0, 2, np.inf], None):
        with pytest.raises(ValueError):
            model.fit(X, bad_y)
    with pytest.raises(ValueError):
        model.fit(np.ones((4, 2)), ["a", "b", "c", "a"])
    assert model.n_features_in_ == 4 and model.bin_table() == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_bins": 1},
        {"max_bins": 2.0},
        {"max_bins": True},
        {"min_samples_leaf": 0},
        {"min_samples_leaf": 1.0},
        {"min_samples_leaf": True},
        {"task": "binary"},
        {"random_state": False},
        {"random_state": -1},
        {"task": "classification"},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        MultivariateBinner(**kwargs).fit(np.eye(4), [0, 1, 2, 3])
