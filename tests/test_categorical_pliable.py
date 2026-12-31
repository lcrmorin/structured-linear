import sqlite3

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate

from structured_linear import ConditionalEffectGrouper, Pliable, ResponseProfileGrouper
from structured_linear.export import to_dict, to_sql
from structured_linear.persistence import load_model, save_model


def fixture():
    x = np.tile(np.linspace(-2, 2, 21), 4)
    c = np.repeat(["A", "B", "C", "D"], 21)
    intercept = np.repeat([-0.8, 0.8, -0.8, 0.8], 21)
    y = intercept + np.where(c < "C", x, -x)
    X = np.empty((len(x), 2), dtype=object)
    X[:, 0], X[:, 1] = x, c
    return X, y, c


def test_separate_intercepts_keep_unshared_effects_and_learned_slopes():
    X, y, _ = fixture()
    grouper = ConditionalEffectGrouper(n_groups=2, mode="slopes")
    model = Pliable(grouper=grouper, intercepts="category", alpha=0.001, tol=1e-9)
    model.fit(X, y)
    assert model.category_map_ == {"A": 0, "B": 0, "C": 1, "D": 1}
    assert model.grouper_ is not grouper and not hasattr(grouper, "category_map_")
    rows = model.effect_table()
    np.testing.assert_allclose(
        [r["intercept"] for r in rows], [-0.8, 0.8, -0.8, 0.8], atol=1e-7
    )
    np.testing.assert_allclose(
        [r["slopes"][0] for r in rows], [1, 1, -1, -1], atol=0.005
    )
    assert rows[0]["slopes"] == rows[1]["slopes"]
    for intercepts in ["shared", "group"]:
        pooled = clone(model).set_params(intercepts=intercepts).fit(X, y)
        assert pooled.predict(X[:1]) == pytest.approx(pooled.predict(X[21:22]))
        assert pooled.score(X, y) < model.score(X, y)
    report = model.grouper_.stability_report(X, y, n_resamples=8, random_state=93)
    assert report["n_successful"] == 8
    assert report["co_membership"][0, 1] == 1


@pytest.mark.parametrize("classification", [False, True])
def test_matches_numeric_pliable_with_explicit_full_indicator_design(classification):
    X, y, cats = fixture()
    if classification:
        y = np.where(y > 0, "yes", "no")
    args = dict(alpha=0.015, tol=1e-9, l1_ratio=0.3)
    weights = np.arange(len(X)) % 3
    model = Pliable(category_feature=1, **args).fit(X, y, sample_weight=weights)
    z = (cats[:, None] == np.unique(cats)).astype(float)
    design = np.column_stack((X[:, 0].astype(float), z))
    reference = Pliable(modifier_features=[1, 2, 3, 4], **args)
    reference.fit(design, y, sample_weight=weights)
    assert model.convergence_report_["converged"]
    scores = model.predict_contributions(X).sum(axis=1)
    np.testing.assert_allclose(
        scores, reference.predict_contributions(design).sum(axis=1), atol=2e-6
    )
    if classification:
        np.testing.assert_allclose(model.predict_proba(X)[:, 1], expit(scores))
        np.testing.assert_array_equal(model.classes_, ["no", "yes"])


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("intercepts", ["shared", "group", "category"])
def test_objective_matches_independent_convex_problem(classification, intercepts):
    cp = pytest.importorskip("cvxpy")
    rng = np.random.default_rng(59)
    x = rng.normal(size=(90, 2))
    cats = np.repeat([0, 1, 2], 30)
    X = np.column_stack((x, cats))
    y = x[:, 0] + np.where(cats == 1, -2, 1) * x[:, 1] + cats / 2
    if classification:
        y = rng.binomial(1, expit(y))
    model = Pliable(
        task="classification" if classification else "regression",
        category_feature=-1,
        intercepts=intercepts,
        grouper=ConditionalEffectGrouper(n_groups=2, mode="slopes"),
        alpha=0.014,
        l1_ratio=0.4,
        intercept_penalty=0.037,
        tol=1e-9,
    ).fit(X, y)
    assert model.converged_
    g = np.array([model.category_map_[c] for c in cats])
    beta = cp.Variable(2)
    theta = cp.Variable((2, 2))
    eta = cp.Variable() + x @ beta + cp.sum(cp.multiply(x, theta[:, g].T), axis=1)
    penalty = 0.014 * (
        0.6
        * sum(
            cp.norm(cp.hstack([beta[j], theta[j, :]])) + cp.norm(theta[j, :])
            for j in range(2)
        )
        + 0.4 * cp.norm1(theta)
    )
    if intercepts != "shared":
        codes = cats if intercepts == "category" else g
        gamma = cp.Variable(max(codes) + 1)
        eta = eta + gamma[codes]
        penalty += 0.037 / 2 * cp.sum_squares(gamma)
    loss = (
        cp.sum(cp.logistic(cp.multiply(1 - 2 * y, eta)))
        if classification
        else cp.sum_squares(y - eta) / 2
    )
    problem = cp.Problem(cp.Minimize(loss / len(y) + penalty))
    problem.solve(
        solver="CLARABEL", tol_gap_abs=1e-10, tol_feas=1e-10, tol_gap_rel=1e-10
    )
    assert model.objective_ == pytest.approx(problem.value, abs=1e-8)
    np.testing.assert_allclose(
        model.predict_contributions(X).sum(axis=1), eta.value, atol=1e-4
    )


def test_fold_specific_grouper_and_shared_unknown_policy():
    X, y, c = fixture()
    estimator = Pliable(
        category_feature=1,
        grouper=ConditionalEffectGrouper(n_groups=2),
        handle_unknown="shared",
        alpha=0.02,
    )
    cv = GroupKFold(n_splits=4)
    result = cross_validate(
        estimator, X, y, groups=c, cv=cv, return_estimator=True, error_score="raise"
    )
    for (_, test), fit in zip(cv.split(X, y, c), result["estimator"]):
        assert c[test[0]] not in fit.category_map_
        shared = (
            fit.estimator_.intercept_
            + X[test, 0].astype(float) * fit.estimator_.coef_[0]
        )
        np.testing.assert_allclose(fit.predict(X[test]), shared)
    search = GridSearchCV(
        estimator,
        {"grouper__n_groups": [1, 2], "alpha": [0.02, 0.1]},
        cv=cv,
        scoring="neg_mean_squared_error",
        error_score="raise",
    )
    search.fit(X, y, groups=c)
    assert len(search.cv_results_["params"]) == 4


def test_rare_levels_zero_weights_and_string_category_dataframe(tmp_path):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame(dict(naf=["A", "A", "B", "B", "C"], x=[1, -1, 1, -1, 1]))
    y = ["no", "yes", "no", "no", "yes"]
    estimator = Pliable(
        task="classification", category_feature="naf", intercepts="category", alpha=0.01
    )
    assert is_classifier(estimator)
    with pytest.raises(ValueError, match="only one class"):
        estimator.fit(X, y)
    estimator.set_params(intercept_penalty=0.03).fit(
        X, y, sample_weight=[1, 1, 1, 1, 0]
    )
    assert "C" not in estimator.category_map_
    with pytest.raises(ValueError, match="Unknown category"):
        estimator.predict(X)
    with pytest.raises(ValueError, match="same order"):
        estimator.predict(X[["x", "naf"]])
    estimator.set_params(handle_unknown="shared")
    path = tmp_path / "estimator.joblib"
    save_model(estimator, path)
    restored = load_model(path)
    np.testing.assert_array_equal(estimator.predict_proba(X), restored.predict_proba(X))
    sql = to_sql(to_dict(restored), probability=True)
    with sqlite3.connect(":memory:") as db:
        db.create_function("EXP", 1, np.exp)
        rows = [
            db.execute(
                f"SELECT {sql} FROM (SELECT ? AS naf, ? AS x)", tuple(row)
            ).fetchone()[0]
            for row in X.to_numpy()
        ]
    np.testing.assert_allclose(rows, restored.predict_proba(X)[:, 1])


def test_constant_modifier_reduces_to_pooled_and_iteration_warning_is_actionable():
    X, y, _ = fixture()
    pooled = Pliable(alpha=0.01).fit(X[:, :1], y)
    grouper = ResponseProfileGrouper(n_groups=1, max_cells=2, min_leaf_rows=10)
    grouped = Pliable(grouper=grouper, alpha=0.01).fit(X, y)
    np.testing.assert_allclose(pooled.predict(X[:, :1]), grouped.predict(X))
    with pytest.warns(ConvergenceWarning, match="optimality="):
        stopped = Pliable(category_feature=1, max_iter=1, tol=1e-12, alpha=0.01).fit(
            X, y
        )
    assert stopped.convergence_report_["stop_reason"] == "max_iter"
    assert pooled.convergence_report_["stop_reason"] == "tolerance"


def test_reject_ambiguous_or_invalid_parameters():
    with pytest.raises(ValueError, match="modifier_features"):
        Pliable(category_feature=1, modifier_features=[0])
    X, y, _ = fixture()
    for arg in [
        dict(intercepts="nonsense"),
        dict(handle_unknown="ignored"),
        dict(intercept_penalty=-1),
        dict(category_feature=8),
    ]:
        with pytest.raises(ValueError):
            Pliable(**{"category_feature": 1, **arg}).fit(X, y)


def test_group_performance_is_out_of_sample_and_tracks_unknowns():
    X, y, _ = fixture()
    model = Pliable(category_feature=1, handle_unknown="shared", alpha=0.02)
    model.fit(X, np.where(y > 0, "yes", "no"))
    table = model.performance_table(
        [[1, "A"], [0, "A"], [0, "new"]], ["yes", "no", "yes"]
    )
    assert table[0]["group"] == 0 and table[0]["count"] == 2
    assert table[0]["auc"] == 1 and not table[0]["fallback"]
    assert (
        table[1]["group"] is None and table[1]["fallback"] and table[1]["auc"] is None
    )
    with pytest.raises(ValueError, match="labels"):
        model.performance_table([[0, "new"]], ["other"])


def test_grouping_report_preserves_numeric_categories_in_json(tmp_path):
    from structured_linear.persistence import load_grouping_report, save_grouping_report

    X, y, _ = fixture()
    X[:, 1] = np.repeat([10, 4, 6, 8], 21)
    fit = ConditionalEffectGrouper(n_groups=2).fit(X, y)
    path = tmp_path / "report.json"
    save_grouping_report(fit.grouping_report_, path)
    assert load_grouping_report(path) == fit.grouping_report_
