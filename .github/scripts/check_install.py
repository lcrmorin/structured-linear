"""Exercise an installed distribution using only the base dependencies."""

import sqlite3
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

import structured_linear as sl
from structured_linear.export import to_dict, to_sql
from structured_linear.persistence import load_model, save_model


def check_estimators():
    X = [[0, 0], [1, 0], [0, 1], [1, 1]]
    y = [0, 1, 1, 3]
    for model in (
        sl.CategoryFusionRegressor(),
        sl.DataSharedLassoRegressor(),
        sl.FusedScorecardRegressor(),
        sl.PliableRegressor(modifier_features=[1]),
    ):
        assert model.fit(X, y).predict(X).shape == (4,)

    labels = [0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0]
    for model in (
        sl.CategoryFusionClassifier(),
        sl.DataSharedLassoClassifier(),
        sl.FusedScorecardClassifier(),
        sl.PliableClassifier(modifier_features=[1]),
    ):
        p = model.fit(X * 3, labels).predict_proba(X)
        assert p.shape == (4, 2)
        np.testing.assert_allclose(p.sum(axis=1), 1)

    scorecard = sl.FusedScorecard().fit(X, y)
    assert scorecard.score_table()
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE inputs (first, second)")
        connection.executemany("INSERT INTO inputs VALUES (?, ?)", X)
        expression = to_sql(to_dict(scorecard), ["first", "second"])
        scores = [
            row[0] for row in connection.execute(f"SELECT {expression} FROM inputs")
        ]
    np.testing.assert_allclose(scores, scorecard.predict(X))


def check_groups_and_curves():
    X = [[x, c] for c in "ABC" for x in range(-10, 11)]
    y = [x if c != "C" else -x for x, c in X]
    for grouper in (
        sl.ConditionalEffectGrouper(n_groups=2),
        sl.GaussianCategoryGrouper(n_groups=2),
        sl.ResponseProfileGrouper(n_groups=2, min_cell_count=1, min_shared_cells=1),
    ):
        assert len(grouper.fit(X, y).category_table()) == 3

    fixed = sl.FixedGrouper({"A": 0, "B": 0, "C": 1})
    local = sl.GroupedModel(LinearRegression(), grouper=fixed).fit(X, y)
    np.testing.assert_allclose(local.predict(X), y, atol=1e-8)
    model = sl.Pliable(
        category_feature=1,
        intercepts="category",
        slope_groups={0: 2},
        splines={0: sl.Spline()},
        handle_unknown="shared",
    )
    path = model.fit_path(X, y, alphas=[0.1, 0.05])
    assert all(row["convergence"]["converged"] for row in sl.path_table(path))
    fitted = path[-1]
    assert len(fitted.group_table(by=0)) == len(fitted.effect_curve(0)) == 2
    assert np.isfinite(fitted.predict([[1, "new"]])).all()
    with TemporaryDirectory() as tmp:
        maps = Path(tmp) / "maps.json"
        fit = Path(tmp) / "fit.joblib"
        sl.save_maps(fitted.slope_maps_, maps, reports=fitted.slope_reports_)
        assert sl.load_maps(maps) == fitted.slope_maps_
        save_model(fitted, fit)
        np.testing.assert_allclose(load_model(fit).predict(X), fitted.predict(X))

    labels = [0, 1, 0, 1]
    p = [0.2, 0.6, 0.7, 0.8]
    (row,) = sl.compare_models(labels, {"example": p})
    assert row["auc"] == 0.75
    assert np.isfinite(sl.calibration_table(labels, p)["calibration_slope"])


def check_model_selection():
    X = [[x, c] for c in "ABC" for x in range(-8, 9)]
    y = [x * (1 if c == "A" else -1) + 0.1 * (x % 3) for x, c in X]
    model = sl.Pliable(
        category_feature=1,
        slope_groups={0: sl.ConsensusGroups(2, n_resamples=3, random_state=17)},
    )
    cv = KFold(n_splits=3, shuffle=True, random_state=17)
    report = sl.cross_validate_models({"grouped": model}, X, y, cv=cv)
    assert report["selected"] == "grouped"
    assert np.isfinite(report["oof"]["grouped"]).all()
    assert sl.select_by_cv(report["folds"])["selected"] == "grouped"
    maps = [row["maps"][0] for row in report["folds"]]
    groups = sl.consensus_map(maps, n_groups=2)
    assert groups["B"] == groups["C"] != groups["A"]

    fit = model.fit(X, y)
    criteria = sl.information_criteria(fit, X, y)
    assert all(np.isfinite(criteria[k]) for k in ("aic", "aicc", "bic"))
    assert 0 < sl.effective_degrees_of_freedom(fit, X, y) <= criteria["rank"]
    rows = [[x, x % 3, c] for x, c in X]
    joint = sl.Pliable(
        category_feature=2, slope_groups={(0, 1): sl.JointGroups(2, weights=(2, 1))}
    ).fit(rows, y)
    assert joint.slope_maps_[0] == joint.slope_maps_[1]
    numeric = np.array([r[:2] for r in rows])
    bins = sl.MultivariateBinner(max_bins=3).fit(numeric, y)
    assert bins.transform(numeric).shape == (len(y), 1)
    assert sum(row["count"] for row in bins.bin_table()) == len(y)

    labels = [0] * len(X) + [1] * len(X)
    binary = sl.Pliable(category_feature=1).fit(X * 2, labels)
    assert sl.separation_diagnostics(binary, X * 2, labels)["status"] == "overlap"

    supported = sl.Pliable(
        category_feature=2,
        slope_groups={
            (0, 1): sl.JointGroups(
                2, min_group_size=20, min_group_fraction=0.25, min_group_events=10
            )
        },
    ).fit(rows * 2, labels)
    support = supported.slope_reports_[0]["support"]
    assert support["min_group_size"] == 26
    assert min(support["counts"]) >= 26 and min(support["events"]) >= 10
    assert sum(support["events"]) == sum(labels)


if __name__ == "__main__":
    assert version("structured-linear") == sl.__version__ == sys.argv[1]
    check_estimators()
    check_groups_and_curves()
    check_model_selection()
    print(f"Installed structured-linear {sl.__version__} passed the smoke tests.")
