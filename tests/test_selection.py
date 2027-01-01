"""Cross-family information criteria, likelihood checks and diagnostics."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from structured_linear import (
    CategoryFusion,
    DataSharedLasso,
    FusedScorecard,
    GroupedModel,
    Pliable,
    Spline,
    compare_information_criteria,
    effective_degrees_of_freedom,
    information_criteria,
)
from structured_linear._criteria_utils import check_size


def sample():
    x = np.arange(60) % 6
    X = np.column_stack((x, np.arange(len(x)) // 20))
    y = np.sin(np.arange(len(x))) + 0.1 * x
    return X, y


def test_gaussian_reference_and_aliases():
    X, y = sample()
    X[:, 1] = 100 * X[:, 0]
    m = Pliable().fit(X, y)
    before = m.predict(X).copy()
    a = information_criteria(m, X, y)
    assert a == m.information_criteria(X, y)
    assert a["status"] == "ok" and a["family"] == "gaussian"
    assert (a["nominal_params"], a["rank"], a["effective_df"], a["n_params"]) == (
        3,
        2,
        2,
        3,
    )
    residual = y - LinearRegression().fit(X, y).predict(X)
    rss = residual @ residual
    n = len(y)
    loss = n * (np.log(2 * np.pi * rss / n) + 1)
    assert_allclose(a["log_likelihood"], -loss / 2)
    assert_allclose(a["deviance"], rss)
    assert_allclose(a["aic"], loss + 6)
    assert_allclose(a["aicc"], loss + 6 + 24 / (n - 4))
    assert_allclose(a["bic"], loss + 3 * np.log(n))
    assert a["aic_edf"] is None
    np.testing.assert_array_equal(m.predict(X), before)
    json.dumps(a, allow_nan=False)


def test_logistic_closed_form_and_class_names():
    X = np.repeat([[0.0], [1.0]], 10, axis=0)
    y = np.where(np.r_[np.arange(10) < 3, np.arange(10) < 8], "yes", "no")
    m = Pliable(alpha=0.1).fit(X, y)
    a = information_criteria(m, X, y)
    ll = np.dot([3, 7, 8, 2], np.log([0.3, 0.7, 0.8, 0.2]))
    assert a["family"] == "bernoulli" and a["n_params"] == 2
    assert_allclose(a["log_likelihood"], ll)
    assert_allclose(a["deviance"], -2 * ll)
    assert_allclose(a["aic"], -2 * ll + 4)
    assert_allclose(a["aicc"], -2 * ll + 4 + 12 / 17)
    assert_allclose(a["bic"], -2 * ll + 2 * np.log(20))
    fit = m.information_criteria(X, y, method="fitted")
    assert fit["aic"] is fit["bic"] is fit["aicc"] is None
    assert fit["log_likelihood"] < ll
    pred = m.predict_proba(X)[np.arange(20), (y == "yes").astype(int)]
    assert_allclose(fit["log_likelihood"], np.log(pred).sum())
    assert_allclose(
        fit["aic_edf"], -2 * fit["log_likelihood"] + 2 * fit["effective_df"]
    )


@pytest.mark.parametrize("overlap", [True, False])
def test_separated_and_quasi_separated_refits(overlap):
    X = np.repeat([[0.0], [1.0]], 10, axis=0)
    y = np.r_[np.zeros(10), np.ones(10)]
    if overlap:
        y[0] = 1
    m = Pliable(alpha=0.1).fit(X, y)
    row = m.information_criteria(X, y)
    assert row["status"] == "unavailable"
    assert "separation" in " ".join(row["warnings"])
    assert row["log_likelihood"] is row["aic"] is row["aicc"] is row["bic"] is None
    assert m.information_criteria(X, y, method="fitted")["status"] == "ok"


def test_perfect_fit_and_small_sample():
    X = np.arange(4).reshape(-1, 1)
    m = Pliable(task="regression").fit(X, X.ravel())
    assert m.information_criteria(X, X.ravel())["aic"] is None
    y = np.array([0, 0, 1, 3])
    row = m.fit(X, y).information_criteria(X, y)
    assert row["status"] == "ok" and row["aicc"] is None
    assert np.isfinite([row["aic"], row["bic"]]).all()


def test_grouped_ridge_edf():
    X, y = sample()
    m = GroupedModel(Ridge(alpha=8)).fit(X, y)
    r = m.information_criteria(X, y)
    assert r["rank"] == 6 and r["n_params"] == 7
    expected = 0
    for level in range(3):
        x = X[X[:, 1] == level, 0]
        ss = ((x - x.mean()) ** 2).sum()
        expected += 1 + ss / (ss + 8)
    assert_allclose(effective_degrees_of_freedom(m, X, y), expected)
    m = GroupedModel(LinearRegression(fit_intercept=False)).fit(X, y)
    assert effective_degrees_of_freedom(m, X, y) == 3


def test_grouped_ridge_withholds_edf_after_iteration_limit():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 4)) * np.logspace(0, 3, 4)
    y = x[:, 0] + rng.normal(size=len(x)) * 0.1
    X = np.column_stack((x, np.arange(len(y)) % 2))
    for limit in [1, 100]:
        model = GroupedModel(Ridge(solver="lsqr", tol=1e-10, max_iter=limit))
        report = model.fit(X, y).information_criteria(X, y, method="fitted")
        if limit == 1:
            assert report["status"] == "unavailable"
            assert report["effective_df"] is report["aic_edf"] is None
            assert "iteration budget" in " ".join(report["warnings"])
        else:
            assert report["status"] == "ok"
            assert 2 < report["effective_df"] < 10


def test_grouped_exclusions():
    X, y = sample()
    with pytest.raises(TypeError, match="LinearRegression"):
        GroupedModel(DecisionTreeRegressor()).fit(X, y).information_criteria(X, y)
    with pytest.raises(ValueError, match="pooled fallback"):
        GroupedModel(Ridge(), min_samples=30).fit(X, y).information_criteria(X, y)
    labels = y > 0
    m = GroupedModel(LogisticRegression()).fit(X, labels)
    # The last group's response is separated except for ties at x=2.
    assert m.information_criteria(X, labels)["status"] == "unavailable"
    assert 3 < effective_degrees_of_freedom(m, X, labels) < 6
    m.fit(X, np.arange(len(y)) % 4 < 2)
    assert m.information_criteria(X, np.arange(len(y)) % 4 < 2)["status"] == "ok"


def test_compare_with_splines_rank_and_undefined_criteria():
    rng = np.random.default_rng(42)
    X = np.column_stack((rng.normal(size=350), np.arange(350) % 4))
    y = X[:, 0] ** 2 + rng.normal(size=len(X))

    def fit(groups):
        return Pliable(
            category_feature=1,
            intercepts="category",
            splines={0: Spline()},
            slope_groups=groups,
            alpha=0.01,
            max_iter=5000,
        ).fit(X, y)

    models = {"shared": fit({}), "varying": fit({0: 2})}
    rows = compare_information_criteria(models, X, y)
    assert [r["model"] for r in rows] == list(models)
    assert [r["nominal_params"] for r in rows] == [11, 17]
    assert [r["rank"] for r in rows] == [10, 16]
    for key in ("aic", "aicc", "bic"):
        assert min(row["delta_" + key] for row in rows) == 0
    assert all(r["delta_aic_edf"] is None for r in rows)
    local = compare_information_criteria(models, X, y, method="fitted")
    assert all(0 < r["effective_df"] <= r["rank"] for r in local)
    assert min(row["delta_aic_edf"] for row in local) == 0
    assert all(r["delta_bic"] is None for r in local)


@pytest.mark.parametrize(
    "m",
    [
        CategoryFusion(),
        FusedScorecard(),
        DataSharedLasso(),
        Pliable(),
        Pliable(category_feature=1),
    ],
)
def test_weighted_fit_and_training_length(m):
    X, y = sample()
    f = clone(m).fit(X, y, sample_weight=np.ones(len(y)))
    with pytest.raises(ValueError, match="sample_weight"):
        information_criteria(f, X, y)
    f.fit(X, y)
    with pytest.raises(ValueError, match="training rows"):
        information_criteria(f, X[:-1], y[:-1])
    assert f.information_criteria(X, y)["status"] == "ok"


def test_invalid_requests_and_convergence():
    X, y = sample()
    with pytest.raises(NotFittedError):
        information_criteria(Pliable(), X, y)
    m = Pliable().fit(X, y)
    with pytest.raises(ValueError, match="method"):
        information_criteria(m, X, y, method="guess")
    with pytest.raises(ValueError, match="finite"):
        information_criteria(m, X, np.full(len(y), np.nan))
    with pytest.raises(TypeError, match="Structured Linear"):
        information_criteria(Ridge().fit(X, y), X, y)
    with pytest.raises(ValueError, match="nonempty"):
        compare_information_criteria({}, X, y)
    classifier = Pliable().fit(X, y > 0)
    with pytest.raises(ValueError, match="same likelihood"):
        compare_information_criteria({"one": m, "two": classifier}, X, y > 0)
    with pytest.raises(ValueError, match="classes"):
        information_criteria(classifier, X, y)
    with pytest.warns(ConvergenceWarning):
        bad = Pliable(max_iter=1, tol=1e-12).fit(X, y)
    rows = compare_information_criteria({"bad": bad, "ok": m}, X, y)
    assert rows[0]["status"] == "unavailable"
    assert rows[0]["delta_bic"] is None and rows[1]["delta_bic"] == 0
    with pytest.raises(ValueError, match="dense design"):
        check_size(1_000_000, 1_000)


def test_pandas_row_alignment():
    pd = pytest.importorskip("pandas")
    X, y = sample()
    X, y = pd.DataFrame(X), pd.Series(y)
    m = Pliable().fit(X, y)
    with pytest.raises(ValueError, match="same order"):
        information_criteria(m, X, y[::-1])


def test_local_logistic_trace_uses_sum_loss():
    X, y = sample()
    labels = y > 0
    m = GroupedModel(LogisticRegression()).fit(X, labels)
    p = m.predict_proba(X)[:, 1]
    expected = 0.0
    for level in range(3):
        idx = X[:, 1] == level
        z = np.column_stack((np.ones(idx.sum()), X[idx, 0]))
        h = z.T @ np.diag(p[idx] * (1 - p[idx])) @ z
        expected += np.trace(np.linalg.solve(h + np.diag([0, 1]), h))
    assert_allclose(effective_degrees_of_freedom(m, X, labels), expected)


def test_refit_required_after_changing_penalty():
    X, y = sample()
    m = Pliable(task="regression").fit(X, y)
    m.set_params(alpha=0.123)
    with pytest.raises(ValueError, match="Refit after changing"):
        information_criteria(m, X, y, method="fitted")
    assert m.fit(X, y).information_criteria(X, y)["status"] == "ok"


def test_invalid_fitted_logit():
    X, y = sample()
    m = Pliable(task="classification").fit(X, y > 0)
    m.intercept_ = np.inf
    row = information_criteria(m, X, y > 0, method="fitted")
    assert row["status"] == "unavailable"
    assert row["aic_edf"] is row["log_likelihood"] is None


def test_saturated_gaussian_still_has_mean_df():
    X = np.arange(6).reshape(-1, 1)
    y = X.ravel().astype(float)
    m = Pliable(task="regression", alpha=0).fit(X, y)
    assert m.information_criteria(X, y)["aic"] is None
    assert m.effective_degrees_of_freedom(X, y) == 2


def test_binary_sparse_level_does_not_invalidate_penalized_trace():
    X = np.column_stack((np.tile([-1, 0, 1], 40), np.arange(120) // 40))
    y = (X[:, 1] > 0) & (np.arange(120) % 4 == 0)
    m = Pliable(
        task="classification",
        category_feature=1,
        intercepts="category",
        intercept_penalty=1 / len(y),
        slope_groups={},
        alpha=0.01,
    ).fit(X, y)
    assert m.information_criteria(X, y)["bic"] is None
    assert 1 < m.effective_degrees_of_freedom(X, y) < 4


def test_extreme_correctly_classified_point_does_not_imply_separation():
    # Both classes occur at x=0 and x=1. The very confident last point
    # leaves the finite optimum essentially unchanged.
    x = np.repeat([0.0, 1.0, 80.0], [10, 10, 1])[:, None]
    y = np.r_[np.arange(10) < 3, np.arange(10) < 7, True]
    model = Pliable(alpha=0.1, max_iter=5000).fit(x, y)
    r = model.information_criteria(x, y)
    assert r["status"] == "ok"
    assert_allclose(
        r["log_likelihood"], 2 * (3 * np.log(0.3) + 7 * np.log(0.7)), atol=1e-10
    )


def test_underflowing_logistic_tail_and_true_separation():
    from structured_linear._criteria_likelihood import (
        _balanced,
        likelihood,
        orthogonal_basis,
    )

    x = np.repeat([0.0, 1.0, 6000.0], [10, 10, 1])
    y = np.r_[np.arange(10) < 3, np.arange(10) < 7, True].astype(float)
    q = orthogonal_basis(np.column_stack((x, np.ones_like(x))))
    ll, deviance, reason = likelihood(y, True, q, None)
    assert reason is None
    assert_allclose(ll, 2 * (3 * np.log(0.3) + 7 * np.log(0.7)), atol=1e-10)
    assert_allclose(deviance, -2 * ll)
    # A true separating direction cannot have positive balancing weights.
    y = (x > 0).astype(float)
    signed = q * (2 * y - 1)[:, None]
    assert not _balanced(signed, np.zeros(len(y)), np.zeros(2), y)


@pytest.mark.parametrize(
    "model",
    [
        Pliable(modifier_features=[1]),
        Pliable(alpha=0),
        Pliable(l1_ratio=1),
        Pliable(category_feature=0, l1_ratio=1),
        Pliable(category_feature=0, alpha=0, intercept_penalty=0.1),
        GroupedModel(
            LogisticRegression(
                **(
                    {"alpha": 0}
                    if "alpha" in LogisticRegression().get_params()
                    else {"penalty": None}
                )
            ),
            group_feature=0,
        ),
    ],
)
def test_fitted_edf_requires_overlap_in_unpenalized_directions(model):
    X = np.column_stack((np.tile([-1, 1], 10), np.repeat([0, 1], 10)))
    y = X[:, 1]
    result = model.fit(X, y).information_criteria(X, y, method="fitted")
    assert result["status"] == "unavailable"
    assert result["effective_df"] is result["aic_edf"] is None
    assert "separation along unpenalized" in result["warnings"][-1]
    assert np.isfinite(result["log_likelihood"])


def test_separated_modifier_with_ties_and_penalized_slope():
    X = np.column_stack((np.tile([-1, 1], 10), np.repeat([0, 1], 10)))
    y = X[:, 1].copy()
    y[:2] = 1  # Balance the nuisance predictor within each outcome.
    free = Pliable(modifier_features=[1]).fit(X, y)
    assert free.effective_degrees_of_freedom(X, y) is None
    # The slope is now penalized even though its L1 curvature is zero.
    penalized = Pliable(alpha=0.01).fit(X, y)
    assert penalized.effective_degrees_of_freedom(X, y) == 2


@pytest.mark.parametrize("mode", ["full", "slopes", "intercepts"])
def test_fusion_separation_only_invalidates_unpenalized_directions(mode):
    X = np.column_stack((np.tile([-1, 1], 10), np.repeat([0, 1], 10)))
    model = CategoryFusion(fusion_mode=mode, alpha=0.01, tol=1e-4)
    # Opposite slopes separate only when segment-specific slopes are free.
    y = X[:, 0] == 2 * X[:, 1] - 1
    result = model.fit(X, y).information_criteria(X, y, method="fitted")
    assert (result["effective_df"] is None) == (mode == "intercepts")
    # A common separating slope is free regardless of the fusion mode.
    y = X[:, 0] > 0
    result = model.fit(X, y).information_criteria(X, y, method="fitted")
    assert result["effective_df"] is None
    assert "separation along unpenalized" in result["warnings"][-1]
