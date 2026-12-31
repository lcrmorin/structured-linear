"""Variable-specific categorical slope maps in Pliable."""

import itertools
import sqlite3

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_validate

from structured_linear import ConditionalEffectGrouper, Pliable
from structured_linear.export import to_dict, to_sql


def crossed(classification=False):
    # Both maps cross, while the third predictor has a common slope.
    cube = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    repeats = 32 if classification else 2
    x = np.tile(np.repeat(cube, repeats, axis=0), (4, 1))
    sector = np.repeat(list("ABCD"), len(cube) * repeats)
    a = np.repeat([-0.6, 0.2, -0.2, 0.6], len(cube) * repeats)
    score = a + np.where(sector < "C", 1.0, -1.0) * x[:, 0]
    score += np.where(np.isin(sector, ["A", "C"]), 0.7, -0.7) * x[:, 1]
    score += 0.4 * x[:, 2]
    X = np.empty((len(x), 4), dtype=object)
    X[:, 0], X[:, 1], X[:, 2], X[:, 3] = x[:, 0], sector, x[:, 1], x[:, 2]
    if classification:
        quantile = (np.arange(len(x)) % repeats + 0.5) / repeats
        return X, np.where(quantile < expit(score), "yes", "no")
    return X, score


@pytest.mark.parametrize("classification", [False, True])
def test_crossing_maps_effects_and_original_intercepts(classification):
    X, y = crossed(classification)
    model = Pliable(category_feature=1, slope_groups={0: 2, 2: 2}, alpha=0, tol=1e-9)
    fit = clone(model).fit(X, y)
    assert fit.convergence_report_["converged"]
    assert fit.slope_maps_ == {
        0: dict(zip("ABCD", [0, 0, 1, 1])),
        2: dict(zip("ABCD", [0, 1, 0, 1])),
        3: dict.fromkeys("ABCD", 0),
    }
    rows = {r["category"]: r for r in fit.effect_table()}
    for c, row in rows.items():
        assert row["slope_groups"] == [fit.slope_maps_[i][c] for i in [0, 2, 3]]
    slopes = np.array([rows[c]["slopes"] for c in "ABCD"])
    intercepts = np.array([rows[c]["intercept"] for c in "ABCD"])
    tol = 0.08 if classification else 1e-7
    np.testing.assert_allclose(intercepts, [-0.6, 0.2, -0.2, 0.6], atol=tol)
    np.testing.assert_allclose(slopes[:, 0], [1, 1, -1, -1], atol=tol)
    np.testing.assert_allclose(slopes[:, 1], [0.7, -0.7, 0.7, -0.7], atol=tol)
    np.testing.assert_allclose(slopes[:, 2], 0.4, atol=tol)
    assert len(set(slopes[:, 2])) == 1
    score = fit.predict_contributions(X).sum(axis=1)
    if classification:
        np.testing.assert_array_equal(fit.classes_, ["no", "yes"])
        np.testing.assert_allclose(fit.predict_proba(X)[:, 1], expit(score))
    else:
        np.testing.assert_allclose(score, y, atol=1e-7)
        np.testing.assert_allclose(fit.predict(X), y, atol=1e-7)


def test_one_full_block_matches_existing_conditional_grouper():
    X, y = crossed()
    kwargs = {
        "task": "regression",
        "category_feature": 1,
        "intercepts": "category",
        "alpha": 0.01,
        "intercept_penalty": 0.03,
        "tol": 1e-9,
    }
    old = Pliable(
        grouper=ConditionalEffectGrouper(mode="slopes", n_groups=2), **kwargs
    ).fit(X, y)
    block = Pliable(slope_groups={(0, 2, 3): 2}, **kwargs).fit(X, y)
    assert block.slope_maps_ == dict.fromkeys([0, 2, 3], old.category_map_)
    np.testing.assert_allclose(block.predict(X), old.predict(X), atol=1e-7)
    assert block.objective_ == pytest.approx(old.objective_, abs=1e-9)


def test_tuple_map_ignores_outside_slopes_and_respects_intercept_policy():
    X, y = crossed()
    # The strongest contrast is on z (AC vs BD), outside the requested block.
    y += np.where(np.isin(X[:, 1], ["A", "C"]), 5, -5) * X[:, 3].astype(float)
    fit = Pliable(
        task="regression",
        category_feature=1,
        slope_groups={(0, 2): 2},
        intercepts="category",
        alpha=0.005,
        tol=1e-9,
    ).fit(X, y)
    assert fit.slope_maps_[0] == fit.slope_maps_[2] == dict(zip("ABCD", [0, 0, 1, 1]))
    assert fit.slope_maps_[3] == dict.fromkeys("ABCD", 0)
    np.testing.assert_allclose(
        fit.category_intercepts_, [-0.6, 0.2, -0.2, 0.6], atol=1e-7
    )
    fit.set_params(intercepts="shared", slope_groups={0: 1}).fit(X, y)
    assert all(set(m.values()) == {0} for m in fit.slope_maps_.values())
    assert len(set(fit.category_intercepts_)) == 1
    assert np.unique(fit.category_coef_, axis=0).shape == (1, 3)


def test_maps_use_multivariable_pilots_even_for_a_single_varying_slope():
    X, _ = crossed()
    sector = X[:, 1]
    x = X[:, 0].astype(float)
    # Marginally the x slopes group AC and BD through correlation with z.
    # Conditional on z, the x slopes group AB and CD.
    X[:, 3] += np.where(np.isin(sector, ["A", "C"]), x, -x)
    y = np.where(sector < "C", x, -x) + 4 * X[:, 3].astype(float)
    fit = Pliable(category_feature=1, slope_groups={0: 2}, alpha=0).fit(X, y)
    assert fit.slope_maps_[0] == dict(zip("ABCD", [0, 0, 1, 1]))
    assert fit.slope_maps_[2] == fit.slope_maps_[3] == dict.fromkeys("ABCD", 0)


def test_named_maps_explicit_sharing_and_sql_with_new_label():
    pd = pytest.importorskip("pandas")
    X, y = crossed()
    frame = pd.DataFrame(X, columns=["x", "naf", "y", "z"])
    model = Pliable(
        category_feature="naf",
        slope_groups={"x": 2, "y": 2, "z": 1},
        intercepts="category",
        alpha=0.01,
        handle_unknown="shared",
    ).fit(frame, y)
    assert set(model.slope_maps_) == {"x", "y", "z"}
    assert model.slope_maps_["z"] == dict.fromkeys("ABCD", 0)
    validation = frame.iloc[::16].copy()
    validation.loc[len(frame)] = [2.0, "new", 1.0, -0.5]
    sql = to_sql(to_dict(model))
    with sqlite3.connect(":memory:") as db:
        predictions = [
            db.execute(
                f"SELECT {sql} FROM (SELECT ? AS x, ? AS naf, ? AS y, ? AS z)", row
            ).fetchone()[0]
            for row in validation.itertuples(index=False, name=None)
        ]
    np.testing.assert_allclose(predictions, model.predict(validation))


def test_fold_maps_exclude_unseen_and_zero_weight_categories():
    X, y = crossed()
    labels = X[:, 1]
    model = Pliable(
        task="regression",
        category_feature=1,
        slope_groups={0: 2, 2: 2},
        handle_unknown="shared",
        alpha=0.01,
    )
    cv = GroupKFold(4)
    result = cross_validate(
        model, X, y, cv=cv, groups=labels, return_estimator=True, error_score="raise"
    )
    for (train, test), fit in zip(cv.split(X, y, labels), result["estimator"]):
        for mapping in fit.slope_maps_.values():
            assert set(mapping) == set(labels[train])
        weighted = clone(model).fit(X, y, sample_weight=(labels != labels[test[0]]))
        assert weighted.slope_maps_ == fit.slope_maps_
        shared = fit.intercept_ + X[test][:, [0, 2, 3]].astype(float) @ fit.coef_
        np.testing.assert_allclose(fit.predict(X[test]), shared)
        fit.set_params(handle_unknown="error")
        with pytest.raises(ValueError, match="Unknown category"):
            fit.predict(X[test])
    assert not hasattr(model, "slope_maps_")


def test_mixed_group_counts_match_weighted_convex_problem():
    cp = pytest.importorskip("cvxpy")
    X, y = crossed()
    weights = 1.0 + np.arange(len(y)) % 5
    fit = Pliable(
        task="regression",
        category_feature=1,
        slope_groups={0: 2, 2: 3},
        intercepts="category",
        intercept_penalty=0.04,
        alpha=0.02,
        l1_ratio=0.4,
        tol=1e-9,
    ).fit(X, y, sample_weight=weights)
    assert fit.converged_
    labels = X[:, 1]
    codes = np.searchsorted(list("ABCD"), labels)
    x = X[:, [0, 2, 3]].astype(float)
    beta, gamma = cp.Variable(3), cp.Variable(4)
    eta = cp.Variable() + x @ beta + gamma[codes]
    # The common predictor has no deviation term in either the score or penalty.
    penalty = 0.02 * cp.sum_squares(gamma) + 0.012 * cp.abs(beta[2])
    for j, (column, n_groups) in enumerate([(0, 2), (2, 3)]):
        mapping = fit.slope_maps_[column]
        assert len(set(mapping.values())) == n_groups
        group = np.array([mapping[label] for label in labels])
        theta = cp.Variable(n_groups)
        eta += cp.multiply(x[:, j], theta[group])
        penalty += 0.012 * (cp.norm(cp.hstack([beta[j], theta])) + cp.norm(theta))
        penalty += 0.008 * cp.norm1(theta)
    loss = (weights / weights.sum()) @ cp.square(y - eta) / 2
    problem = cp.Problem(cp.Minimize(loss + penalty))
    problem.solve(
        solver="CLARABEL", tol_gap_abs=1e-10, tol_feas=1e-10, tol_gap_rel=1e-10
    )
    assert fit.objective_ == pytest.approx(problem.value, abs=1e-8)
    np.testing.assert_allclose(fit.predict(X), eta.value, atol=1e-4)


@pytest.mark.parametrize(
    "groups",
    [
        {0: 0},
        {0: 1.5},
        {0: True},
        {0: 5},
        {1: 2},
        {4: 2},
        {"unknown": 2},
        {(): 2},
        {(0, 0): 2},
        {(0, 2): 2, 2: 2},
    ],
)
def test_invalid_maps(groups):
    X, y = crossed()
    with pytest.raises(ValueError):
        Pliable(category_feature=1, slope_groups=groups).fit(X, y)


def test_cannot_combine_two_grouping_instructions():
    X, y = crossed()
    with pytest.raises(ValueError):
        Pliable(
            category_feature=1,
            grouper=ConditionalEffectGrouper(n_groups=2),
            slope_groups={0: 2},
        ).fit(X, y)


def test_one_class_pilot_and_slope_reports_survive_round_trip(tmp_path):
    from structured_linear.persistence import load_model, save_model

    X, y = crossed(classification=True)
    y[X[:, 1] == "D"] = "no"
    fit = Pliable(category_feature=1, slope_groups={(0, 2): 2}, alpha=0.01)
    with pytest.raises(ValueError, match="only one class"):
        fit.fit(X, y)
    fit.set_params(intercept_penalty=0.02).fit(X, y)
    path = tmp_path / "variable.joblib"
    save_model(fit, path)
    result = load_model(path)
    assert result.slope_maps_ == fit.slope_maps_
    assert set(result.slope_reports_) == {0, 2}
    assert result.slope_reports_[0]["predictors"] == [0, 2]
    pilots = result.slope_reports_[2]["pilots"]
    assert {r["category"] for r in pilots if r["status"] == "pooled_single_class"} == {
        "D"
    }
    np.testing.assert_allclose(result.predict_proba(X), fit.predict_proba(X))


def test_grid_search_keeps_each_variable_map_local_and_refit_clears_previous_maps():
    from sklearn.model_selection import GridSearchCV

    X, y = crossed()
    model = Pliable(category_feature=1, alpha=0.001)
    search = GridSearchCV(
        model,
        {"slope_groups": [{}, {(0, 2): 2}, {0: 2, 2: 2}]},
        cv=GroupKFold(4),
        scoring="neg_mean_squared_error",
        error_score="raise",
    )
    model.set_params(handle_unknown="shared")
    search.fit(X, y, groups=X[:, 1])
    fit = search.best_estimator_.estimator_
    assert len(search.cv_results_["params"]) == 3
    assert hasattr(fit, "slope_maps_")
    fit.set_params(slope_groups=None).fit(X, y)
    assert not hasattr(fit, "slope_maps_")
    assert not hasattr(fit, "slope_reports_")
    assert "slope_groups" not in fit.effect_table()[0]


def test_empty_spec_matches_one_group_with_retained_intercepts():
    X, y = crossed(classification=True)
    kwargs = {
        "task": "classification",
        "category_feature": 1,
        "intercepts": "category",
        "alpha": 0.006,
    }
    common = Pliable(slope_groups={}, **kwargs).fit(X, y)
    prior = Pliable(
        grouper=ConditionalEffectGrouper(n_groups=1, mode="slopes"), **kwargs
    ).fit(X, y)
    assert common.interaction_coef_.shape == (3, 0)
    assert common.slope_reports_ == {}
    np.testing.assert_allclose(common.decision_function(X), prior.decision_function(X))


def test_slope_groups_requires_a_mapping_and_a_category_feature():
    X, y = crossed()
    with pytest.raises(TypeError, match="slope_groups"):
        Pliable(category_feature=1, slope_groups=[2, 2, 1]).fit(X, y)
    with pytest.raises(ValueError, match="category_feature"):
        Pliable(slope_groups={0: 2})
