"""Cross-family model diagnostics, plotting and paths."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression

from structured_linear import (
    CategoryFusion,
    ConditionalEffectGrouper,
    DataSharedLasso,
    FixedGrouper,
    FusedScorecard,
    GroupedModel,
    Pliable,
    Spline,
    fit_path,
    load_maps,
    path_table,
    plot_coefficients,
    plot_groups,
    save_maps,
    summary,
)


def sample():
    X = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (12, 1))
    y = np.random.default_rng(42).binomial(1, np.tile([0.3, 0.6, 0.7, 0.3], 12))
    return X, y


FAMILIES = [
    Pliable(),
    Pliable(category_feature=1),
    FusedScorecard(),
    CategoryFusion(),
    DataSharedLasso(),
]


@pytest.mark.parametrize("model", FAMILIES)
@pytest.mark.parametrize("extra", [2, 0.25])
def test_auto_task_ignores_zero_weight_labels(model, extra):
    X, y = sample()
    expected = clone(model).fit(X, y)
    fit = clone(model).fit(
        np.vstack([X, [2, 2]]),
        np.append(y, extra),
        sample_weight=np.r_[np.ones(len(X)), 0.0],
    )
    assert fit.task_ == "classification"
    np.testing.assert_array_equal(fit.classes_, expected.classes_)
    np.testing.assert_allclose(
        fit.predict_proba(X), expected.predict_proba(X), atol=1e-6
    )


@pytest.mark.parametrize("binary", [False, True])
def test_auto_reuses_numeric_warm_start_only_when_compatible(binary):
    X, y = sample()
    X = X.astype(float)
    if not binary:
        y = y + 0.1 * X[:, 0]
    fit = Pliable(warm_start=True, alpha=0.005, modifier_features=[1], tol=1e-7)
    fit.fit(X, y)
    iters = fit.convergence_report_["n_iter"]
    first = fit.predict(X)
    fit.fit(X, y)
    assert fit.convergence_report_["n_iter"] < iters
    np.testing.assert_allclose(fit.predict(X), first, atol=1e-6)
    with pytest.raises(ValueError):
        fit.fit(X[:-1], y)
    np.testing.assert_allclose(fit.predict(X), first, atol=1e-6)
    fit.set_params(alpha=0.02).fit(
        X, np.arange(len(y)) if binary else (y > 0.5).astype(int)
    )
    assert fit.task_ == ("regression" if binary else "classification")
    assert fit.estimator_.alpha == 0.02


@pytest.mark.parametrize("model", FAMILIES)
@pytest.mark.parametrize("binary", [False, True])
def test_paths_keep_independent_fits_order_validation_and_effects(model, binary):
    X, y = sample()
    if not binary:
        y = y + X[:, 0] * 0.1
    weights = np.linspace(1, 2, len(X))
    path = model.fit_path(X, y, [0.03, 0.01, 0.03], sample_weight=weights)
    assert not hasattr(model, "estimator_")
    rows = path_table(path, X, y)
    assert [r["alpha"] for r in rows] == [0.03, 0.01, 0.03]
    assert path[0] is not path[2]
    for row, point in zip(rows, path):
        assert summary(point) == point.summary() == point.estimator_.summary()
        assert row["task"] == ("classification" if binary else "regression")
        assert row["coefficients"] and row["complexity"]
        assert row["settings"]["alpha"] == row["alpha"]
        assert row["convergence"]["converged"]
        if binary:
            p = point.predict_proba(X)[np.arange(len(y)), y]
            expected = -np.log(p).mean()
        else:
            expected = np.mean((point.predict(X) - y) ** 2)
        assert row["validation_loss"] == pytest.approx(expected)
        if row["family"] == "FusedScorecard":
            assert row["bands"] == point.score_table()
        if row["family"] == "CategoryFusion":
            assert len(row["memberships"]) == 2
    assert "validation_loss" not in path_table(path)[0]


def test_path_validation_and_convergence():
    X, y = sample()
    with pytest.raises(ValueError, match="alphas"):
        fit_path(Pliable(), X, y, [])
    with pytest.raises(ValueError, match="both"):
        path_table([], X)
    with pytest.raises(ValueError, match="labels"):
        path_table(fit_path(Pliable(), X, y, [0.03]), X, y + 2)
    for factory in (Pliable, DataSharedLasso, CategoryFusion, FusedScorecard):
        with pytest.warns(ConvergenceWarning):
            (m,) = fit_path(
                factory(task="classification", max_iter=1, tol=1e-14), X, y, [1e-6]
            )
        assert not m.summary()["convergence"]["converged"]
        assert m.convergence_report_["n_iter"] == 1
    card = FusedScorecard(task="regression", path_alphas=[0.1, 0.001]).fit(X, y)
    assert len(card.alphas_) == len(card.convergence_path_) == 3
    assert card.convergence_report_ == card.convergence_path_[1]


@pytest.mark.parametrize("model", FAMILIES)
def test_plot_coefficients_consistent_with_records(model):
    figure = pytest.importorskip("matplotlib.figure")
    X, y = sample()
    fit = clone(model).fit(X, y)
    ax = figure.Figure().subplots()
    assert plot_coefficients(fit, ax=ax) is ax
    coeffs = path_table([fit])[0]["coefficients"]
    np.testing.assert_allclose(
        [p.get_width() for p in ax.patches], [c["coefficient"] for c in coeffs]
    )
    if isinstance(model.classifier, type(CategoryFusion(task="classification"))):
        groups = plot_groups(fit, ax=figure.Figure().subplots())
        assert sum(p.get_width() for p in groups.patches) == 2


def test_plotting_and_reuse_across_models(tmp_path):
    pd = pytest.importorskip("pandas")
    figure = pytest.importorskip("matplotlib.figure")
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        dict(
            sector=np.repeat(list("ABCD"), 80),
            turnover=rng.normal(size=320),
            autonomy=rng.normal(size=320),
        )
    )
    y = (X.turnover * np.where(X.sector < "C", 1, -1) + rng.normal(size=320)).to_numpy()
    model = Pliable(
        category_feature="sector",
        splines={"turnover": Spline(), "autonomy": Spline()},
        slope_groups={"turnover": 2, "autonomy": 2},
        alpha=0.01,
    ).fit(X, y)
    path = tmp_path / "maps.json"
    save_maps(model.slope_maps_, path, reports=model.slope_reports_)
    maps, reports = load_maps(path, return_reports=True)
    assert maps == model.slope_maps_
    table = path_table([model])[0]
    assert table["memberships"] == maps
    assert table["complexity"]["groups_by_feature"] == {"turnover": 2, "autonomy": 2}
    assert set(reports) == set(maps)
    counts = [r["count"] for r in model.group_table(by="turnover")]
    ax = plot_groups(model, by="turnover", ax=figure.Figure().subplots())
    assert [r.get_width() for r in ax.patches] == counts
    costs = plot_groups(
        model, by="turnover", kind="cost", ax=figure.Figure().subplots()
    )
    assert [r.get_height() for r in costs.patches] == [
        m["cost"] for m in reports["turnover"]["merges"]
    ]
    ax = model.plot_coefficients(feature="intercept", ax=figure.Figure().subplots())
    assert len(ax.patches) == 4
    local = GroupedModel(
        LinearRegression(),
        group_feature="sector",
        grouper=FixedGrouper(maps["turnover"]),
    ).fit(X, y)
    assert local.summary()["complexity"]["local_models"] == 2
    for fitted in [
        local,
        local.grouper_,
        ConditionalEffectGrouper(n_groups=2, category_feature="sector").fit(X, y),
    ]:
        ax = plot_groups(fitted, ax=figure.Figure().subplots())
        assert sum(p.get_width() for p in ax.patches) == len(X)
    with pytest.raises(ValueError, match="merge costs"):
        plot_groups(local, kind="cost")
    with pytest.raises(ValueError, match="No coefficients"):
        plot_coefficients(model, feature="absent")


def test_validation_outcomes_must_align_with_inputs():
    pd = pytest.importorskip("pandas")
    X, y = sample()
    frame = pd.DataFrame(X, columns=["value", "sector"])
    path = Pliable(category_feature="sector").fit_path(frame, y, [0.1])
    with pytest.raises(ValueError, match="same order"):
        path_table(path, frame, pd.Series(y).iloc[::-1])
    with pytest.raises(ValueError, match="vector"):
        path_table(path, frame, y[:, None])
