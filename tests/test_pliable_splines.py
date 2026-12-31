"""Spline blocks in categorical Pliable, checked against explicit expansion."""

import numpy as np
import pytest
from sklearn.base import clone

from structured_linear import Pliable, Spline
from structured_linear.export import to_dict
from structured_linear.persistence import load_model, save_model


def sample(binary=False):
    rng = np.random.default_rng(108)
    sector = np.repeat(list("ABCD"), 48)
    a, b, x = rng.normal(size=(3, len(sector)))
    signal = np.where(sector < "C", a, -a) + 0.6 * b**2 + 0.3 * x
    y = signal + rng.normal(scale=0.5, size=len(sector))
    X = np.empty((len(sector), 4), dtype=object)
    X[:, 0], X[:, 1], X[:, 2], X[:, 3] = 100 * np.sinh(a), sector, b, x
    X[::7, 0] = np.nan
    X[::9, 2] = np.nan
    return X, np.where(y > 0, "yes", "no") if binary else y


@pytest.mark.parametrize("binary", [False, True])
def test_selective_splines_match_explicit_training_and_scoring(binary):
    X, y = sample(binary)
    params = {
        "alpha": 0.01,
        "intercepts": "category",
        "intercept_penalty": 0.01,
        "handle_unknown": "shared",
        "tol": 1e-7,
    }
    a, b = Spline(asinh_scale=100.0), Spline(n_knots=4)
    model = Pliable(
        category_feature=1, splines={2: b, 0: a}, slope_groups={0: 2}, **params
    ).fit(X, y)
    assert model.task_ == ("classification" if binary else "regression")
    assert set(model.splines_) == {0, 2}
    assert not hasattr(a, "knots_") and not hasattr(b, "knots_")
    a.fit(X[:, [0]])
    b.fit(X[:, [2]])

    def expand(rows):
        return np.column_stack(
            [a.transform(rows[:, [0]]), b.transform(rows[:, [2]]), rows[:, [3, 1]]]
        )

    # Omit the missing flag from the varying block even for a grouped spline.
    n = a.n_features_out_
    block = tuple(range(n - 1))
    manual = Pliable(category_feature=-1, slope_groups={block: 2}, **params).fit(
        expand(X), y
    )
    assert model.slope_maps_[0] == manual.slope_maps_[0]
    assert set(model.slope_maps_[2].values()) == {0}
    assert set(model.slope_maps_[3].values()) == {0}
    expected = {r["category"]: r for r in manual.effect_table()}
    for row in model.effect_table():
        reference = expected[row["category"]]
        assert row["slope_groups"] == reference["slope_groups"]
        assert row["intercept"] == pytest.approx(reference["intercept"], abs=1e-8)
        np.testing.assert_allclose(row["slopes"], reference["slopes"], atol=1e-8)

    rows = X[::5].copy()
    rows[0, 1] = "unknown"
    rows[1, 0] = 1e6
    terms = manual.predict_contributions(expand(rows))
    by_input = np.column_stack(
        [
            terms[:, 0],
            terms[:, 1 : n + 1].sum(axis=1),
            terms[:, -1],
            terms[:, n + 1 : -2].sum(axis=1),
            terms[:, -2],
        ]
    )
    np.testing.assert_allclose(model.predict_contributions(rows), by_input, atol=1e-8)
    if binary:
        np.testing.assert_allclose(
            model.predict_proba(rows), manual.predict_proba(expand(rows)), atol=1e-8
        )
    else:
        np.testing.assert_allclose(
            model.predict(rows), manual.predict(expand(rows)), atol=1e-8
        )


def test_named_curve_is_the_change_in_log_odds_and_round_trips(tmp_path):
    pd = pytest.importorskip("pandas")
    X, y = sample(binary=True)
    frame = pd.DataFrame(X, columns=["turnover", "sector", "margin", "linear"])
    model = Pliable(
        category_feature="sector",
        splines={"turnover": Spline(asinh_scale=100), "margin": Spline()},
        slope_groups={("turnover", "margin"): 2},
        intercepts="category",
        alpha=0.01,
    ).fit(frame, y)
    assert model.slope_maps_["turnover"] == model.slope_maps_["margin"]
    formula = model.formula("A")
    assert formula.startswith("logit P(y='yes' | x, sector='A') = ")
    assert "B(turnover)" in formula and "missing(margin)" in formula
    path = tmp_path / "spline.joblib"
    save_model(model, path)
    restored = load_model(path)
    assert restored.formula("A") == formula
    np.testing.assert_allclose(
        restored.predict_proba(frame), model.predict_proba(frame)
    )
    values = [-1e6, model.splines_["turnover"].reference_, 1e6]
    curves = restored.effect_curve("turnover", values=values)
    assert len(curves) == 2
    assert {s for curve in curves for s in curve["categories"]} == set("ABCD")
    for curve in curves:
        np.testing.assert_allclose(curve["values"], values)
        for sector in curve["categories"]:
            assert curve["group"] == model.slope_maps_["turnover"][sector]
            rows = pd.DataFrame(
                {"turnover": values, "sector": sector, "margin": 0.75, "linear": -0.5}
            )
            scores = model.decision_function(rows)
            np.testing.assert_allclose(curve["effect"], scores - scores[1], atol=1e-10)
    # A raw linear scoring dictionary would silently drop basis terms.
    with pytest.raises(ValueError, match="(?i)spline"):
        to_dict(model)


def test_basis_and_groups_ignore_zero_weight_rows_and_reset_on_refit():
    X, y = sample()
    X[X[:, 1] == "D", 0] = 1e6
    train = X[:, 1] != "D"
    template = Pliable(
        task="regression",
        category_feature=1,
        splines={0: Spline(), 2: Spline()},
        slope_groups={0: 2},
        alpha=0.02,
    )
    weighted = clone(template).fit(X, y, sample_weight=train)
    subset = clone(template).fit(X[train], y[train])
    np.testing.assert_allclose(weighted.splines_[0].knots_, subset.splines_[0].knots_)
    assert weighted.slope_maps_ == subset.slope_maps_
    assert set(weighted.slope_maps_[0]) == set("ABC")
    assert not hasattr(template, "splines_")
    with pytest.raises(ValueError, match="Unknown category"):
        weighted.predict(X[~train])
    weighted.set_params(slope_groups={}).fit(X, y)
    assert weighted.splines_[0].upper_ > subset.splines_[0].upper_
    assert len(weighted.effect_curve(0)) == 1
    assert set(weighted.slope_maps_[0]) == set("ABCD")


def test_plot_effect_draws_fitted_curves_on_supplied_axes():
    figure = pytest.importorskip("matplotlib.figure")
    X, y = sample()
    model = Pliable(
        category_feature=1,
        splines={0: Spline(), 2: Spline()},
        slope_groups={0: 2},
        alpha=0.01,
    ).fit(X, y)
    ax = figure.Figure().subplots()
    assert model.plot_effect(0, ax=ax) is ax
    for curve in model.effect_curve(0):
        assert any(
            np.array_equal(line.get_xdata(), curve["values"])
            and np.allclose(line.get_ydata(), curve["effect"])
            for line in ax.lines
        )


@pytest.mark.parametrize("task", ["auto", "classification"])
def test_plot_labels_use_fitted_group_ids_without_changing_predictions(task):
    figure = pytest.importorskip("matplotlib.figure")
    X, y = sample(binary=True)
    model = Pliable(
        task=task,
        category_feature=1,
        splines={0: Spline(), 2: Spline()},
        slope_groups={0: 2},
        alpha=0.01,
    ).fit(X, y)
    before = model.predict_proba(X)
    groups = model.slope_maps_[0].copy()
    first, second = figure.Figure().subplots(1, 2)
    model.plot_effect(0, ax=first, group_labels={1: "G2", 0: "G1"})
    model.plot_effect(2, ax=second, group_labels={1: "G2"})
    assert first.get_legend_handles_labels()[1] == ["G1", "G2"]
    assert second.get_legend_handles_labels()[1] == ["Shared"]
    assert groups == model.slope_maps_[0]
    np.testing.assert_array_equal(before, model.predict_proba(X))
    with pytest.raises(TypeError, match="group_labels"):
        model.plot_effect(0, ax=first, group_labels=["G1", "G2"])


@pytest.mark.parametrize("splines", [{1: Spline()}, {9: Spline()}, {0: "cubic"}])
def test_invalid_spline_specifications(splines):
    X, y = sample()
    X[:, [0, 2]] = np.nan_to_num(X[:, [0, 2]].astype(float))
    with pytest.raises((TypeError, ValueError)):
        Pliable(category_feature=1, splines=splines).fit(X, y)


def test_missing_values_require_a_spline_or_prior_imputation():
    X, y = sample()
    with pytest.raises(ValueError):
        Pliable(category_feature=1, splines={0: Spline()}).fit(X, y)


def test_spline_clone_cross_validation_and_terms():
    from sklearn.model_selection import GroupKFold, cross_validate

    X, y = sample()
    X[X[:, 1] == "D", 0] += 1e5
    template = Pliable(
        category_feature=1,
        splines={0: Spline(), 2: Spline()},
        slope_groups={0: 2},
        handle_unknown="shared",
        alpha=0.01,
    )
    assert set(clone(template).get_params()["splines"]) == {0, 2}
    splits = list(GroupKFold(4).split(X, y, groups=X[:, 1]))
    results = cross_validate(
        template,
        X,
        y,
        cv=splits,
        scoring="neg_mean_squared_error",
        return_estimator=True,
        error_score="raise",
    )
    for model, (train, test) in zip(results["estimator"], splits):
        observed = X[train, 0].astype(float)
        assert np.isclose(model.splines_[0].upper_, np.nanquantile(observed, 0.99))
        assert not set(model.slope_maps_[0]).intersection(X[test, 1])
        row = model.effect_table()[0]
        assert len(row["terms"]) == len(row["slopes"]) == len(row["slope_groups"])
        assert row["terms"][-2:] == ["x2_missing", "x3"]
        assert "x1=" in model.formula(X[test[0], 1])
        assert model.effect_curve(3, [0, 1])[0]["effect"][0] == 0


def test_spline_common_map_and_no_grouping_spec():
    from structured_linear import ConditionalEffectGrouper

    X, y = sample()
    for grouper, expected in [(None, 4), (ConditionalEffectGrouper(n_groups=2), 2)]:
        model = Pliable(
            category_feature=1,
            grouper=grouper,
            splines={0: Spline(), 2: Spline()},
            alpha=0.02,
            intercepts="category",
        ).fit(X, y)
        assert len(model.effect_curve(2)) == expected
        rows = model.effect_table()
        assert len({r["slopes"][6] for r in rows}) == 1
        for row in rows:
            assert np.isfinite(row["intercept"])
        with pytest.raises(ValueError, match="linear"):
            model.effect_curve(3)
        with pytest.raises(ValueError, match="category_feature"):
            model.effect_curve(1)
        with pytest.raises(ValueError, match="Unknown category"):
            model.formula("unseen")


def test_only_categorical_pliable_accepts_splines():
    with pytest.raises(ValueError, match="category_feature"):
        Pliable(splines={0: Spline()})
