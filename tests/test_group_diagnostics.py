"""Grouping diagnostics use raw predictors, original labels and training-only fits."""

from copy import deepcopy

import numpy as np
import pytest

from structured_linear import (
    ConditionalEffectGrouper,
    GaussianCategoryGrouper,
    Pliable,
    Spline,
)


def sample():
    X = np.empty((240, 3), dtype=object)
    X[:, 1] = np.repeat(list("ABCD"), 60)
    X[:, 0] = np.tile(np.linspace(-4, 4, 60), 4)
    X[:, 2] = np.tile(np.sin(np.arange(60)), 4)
    y = np.tanh(X[:, 0].astype(float)) * np.where(X[:, 1] < "C", 1, -1)
    y += X[:, 2].astype(float) * np.where(np.isin(X[:, 1], ["A", "C"]), 1, -1)
    return X, y


def test_training_table_crosses_original_named_maps_and_uses_positive_rows():
    pd = pytest.importorskip("pandas")
    X, y = sample()
    X[1, 0] = np.nan
    frame = pd.DataFrame(X, columns=["size", "sector", "margin"])
    weights = np.ones(len(y))
    weights[0], weights[2] = 0, 3
    model = Pliable(
        category_feature="sector",
        splines={"size": Spline()},
        slope_groups={"size": 2, "margin": 2},
        alpha=0.01,
    ).fit(frame, y, sample_weight=weights)

    size = model.group_table(by="size")
    assert [r["categories"] for r in size] == [["A", "B"], ["C", "D"]]
    assert [r["count"] for r in size] == [119, 120]
    assert size[0]["events"] is None
    assert size[0]["observed"] == pytest.approx(y[1:120].mean())
    assert size[0]["features"]["size"] == {"min": -4, "max": 4, "missing": 1}
    assert [r["group"] for r in model.group_table(by="sector")] == list("ABCD")
    assert model.group_table(by="category") == model.group_table(by=1)
    crossed = model.group_table(by=["size", "margin"])
    assert crossed == model.group_table(by=(0, -1))
    assert {row["group"] for row in crossed} == {(0, 0), (0, 1), (1, 0), (1, 1)}
    crossed[0]["features"]["size"]["missing"] = 9
    assert model.group_table(by=0) == size
    for bad in [[], ["sector", "margin"], ["size", 0], "invalid"]:
        with pytest.raises(ValueError):
            model.group_table(by=bad)


def test_group_performance_uses_evaluation_outcomes_and_reports_fallback():
    X, y = sample()
    X[:60, 0] = np.nan
    target = np.where(y > 0, "yes", "no")
    target[:60] = "no"
    model = Pliable(
        category_feature=1,
        task="classification",
        handle_unknown="shared",
        intercept_penalty=0.01,
        splines={0: Spline()},
        slope_groups={0: 2},
        alpha=0.01,
    ).fit(X, target)
    original = model.group_table(by=1)[0]
    assert original["single_class"] and original["non_events"] == 60
    assert original["features"][0] == {"min": None, "max": None, "missing": 60}
    before = deepcopy(model.group_table(by=0))
    assert sum(r["events"] for r in before) == (target == "yes").sum()

    test = X.copy()
    test[0, 1] = "other"
    observed = np.where(np.arange(len(y)) % 3, "no", "yes")
    rows = model.performance_table(test, observed, by=[0, 2])
    unknown, *known = rows
    assert unknown["fallback"] and unknown["group"] is None
    assert unknown["categories"] == ["other"]
    assert unknown["single_class"] and unknown["auc"] is None
    assert unknown["calibration_slope"] is unknown["calibration_intercept"] is None
    assert len(known) == 2
    for row in known:
        assert not row["fallback"]
        assert row["calibration_intercept"] is not None
        mask = np.isin(test[:, 1], row["categories"])
        assert row["events"] == (observed[mask] == "yes").sum()
        assert row["mean_predicted"] == pytest.approx(
            model.predict_proba(test[mask])[:, 1].mean()
        )
    assert model.group_table(by=0) == before


def test_support_plot_training_range_uses_original_units_and_ignores_missing():
    figure = pytest.importorskip("matplotlib.figure")
    X, y = sample()
    X[:10, 0] = np.nan
    model = Pliable(category_feature=1, splines={0: Spline()}, alpha=0.01).fit(X, y)
    ax = figure.Figure().subplots()
    model.plot_effect(
        0, [-6, 0, 6], show_support=True, ax=ax, group_labels={0: "First"}
    )
    assert ax.get_legend_handles_labels()[1][0] == "First (n=50)"
    np.testing.assert_allclose(ax.lines[1].get_xdata(), [X[10, 0], 4])
    np.testing.assert_allclose(ax.lines[3].get_xdata(), [-4, 4])


def test_gaussian_omits_unused_flags_only_for_grouping():
    X, y = sample()
    template = GaussianCategoryGrouper(n_groups=2, anchor=np.zeros(8))
    model = Pliable(
        category_feature=1, splines={0: Spline()}, grouper=template, alpha=0.01
    ).fit(X, y)
    assert model.grouper_.n_features_in_ == 8  # first spline (6), category and margin
    assert len(model.effect_table()[0]["slopes"]) == 8
    assert len(template.anchor) == 8
    assert np.isfinite(model.predict([[np.nan, "A", 0]])).all()
    # The observed values remain full rank in all four sectors.
    X[::12, 0] = np.nan
    model.fit(X, y)
    assert model.grouper_.n_features_in_ == 9
    X[:, 2] = 0
    with pytest.raises(ValueError, match="identifiable"):
        model.fit(X, y)


def test_stability_refits_knots_and_reports_each_map_once_per_draw(monkeypatch):
    pd = pytest.importorskip("pandas")
    X, y = sample()
    X = pd.DataFrame(X, columns=["size", "sector", "margin"])
    model = Pliable(
        category_feature="sector",
        splines={"size": Spline()},
        slope_groups={"size": 2, "margin": 2},
        alpha=0.01,
    ).fit(X, y)
    knots = model.splines_["size"].knots_.copy()
    maps = deepcopy(model.slope_maps_)
    fitted_knots = []
    fit = Spline.fit

    def track(self, *args, **kwargs):
        result = fit(self, *args, **kwargs)
        fitted_knots.append(result.knots_)
        return result

    monkeypatch.setattr(Spline, "fit", track)
    kwargs = {"n_resamples": 4, "random_state": 4}
    reports = model.stability_report(X, y, **kwargs)
    assert set(reports) == {"size", "margin"}
    assert len(fitted_knots) == 4
    assert any(not np.array_equal(k, knots) for k in fitted_knots)
    assert reports["size"]["n_successful"] == 4
    np.testing.assert_equal(
        reports["size"], model.stability_report(X, y, by="size", **kwargs)
    )
    crossed = model.stability_report(X, y, by=["size", "margin"], **kwargs)
    np.testing.assert_array_equal(crossed["co_membership"], np.eye(4))
    np.testing.assert_array_equal(model.splines_["size"].knots_, knots)
    assert model.slope_maps_ == maps


def test_stability_by_entity_excludes_absent_labels_and_failed_draws():
    X, y = sample()
    weights = np.ones(len(y))
    weights[X[:, 1] == "D"] = 0
    model = Pliable(
        category_feature=1,
        splines={0: Spline()},
        grouper=ConditionalEffectGrouper(n_groups=2),
        alpha=0.02,
    ).fit(X, y, sample_weight=weights)

    with pytest.raises(ValueError, match="training"):
        model.stability_report(X, y, n_resamples=1)

    report = model.stability_report(
        X,
        y,
        by=0,
        groups=X[:, 1],
        sample_weight=weights,
        n_resamples=10,
        random_state=8,
    )
    assert report["categories"] == ["A", "B", "C"]
    # Recreate just the entity draws. A single distinct entity cannot form two groups.
    rng = np.random.RandomState(8)
    counts = np.zeros((3, 3), dtype=int)
    for record in report["resamples"]:
        present = np.unique(rng.randint(3, size=3))
        if len(present) == 1:
            assert record["error"] and record["group_sizes"] is None
        else:
            assert record["error"] is None
            assert sum(record["group_sizes"]) == 180
            counts[np.ix_(present, present)] += 1
    assert report["n_failed"] > 0
    np.testing.assert_array_equal(report["joint_counts"], counts)
    np.testing.assert_allclose(
        report["co_membership"] * counts, report["co_membership_counts"]
    )


def test_entity_counts_and_calibration_match_for_both_routes():
    from sklearn.linear_model import LogisticRegression

    from structured_linear import FixedGrouper, GroupedModel, calibration_table

    X, y = sample()
    y = (y > 0).astype(int)
    ids = np.tile(np.arange(60), 4)
    grouper = FixedGrouper(dict(A=0, B=0, C=1, D=1))
    for model in (
        GroupedModel(LogisticRegression(), group_feature=1, grouper=grouper),
        Pliable(category_feature=1, grouper=grouper, alpha=0.01),
    ):
        model.fit(X, y)
        training = model.group_table(categories=X[:, 1], entity_ids=ids)
        scores = model.performance_table(X, y, entity_ids=ids)
        for train, row in zip(training, scores):
            assert train["n_entities"] == row["n_entities"] == 60
            assert train["count"] == row["count"] == 120
            assert not train["fallback"] and not row["fallback"]
            idx = np.isin(X[:, 1], train["categories"])
            stats = calibration_table(y[idx], model.predict_proba(X[idx])[:, 1])
            for key in ["calibration_slope", "calibration_intercept"]:
                assert row[key] == pytest.approx(stats[key])
        assert "n_entities" not in model.group_table()[0]
        with pytest.raises(ValueError, match="both"):
            model.group_table(entity_ids=ids)
        with pytest.raises(ValueError, match="counts"):
            model.group_table(categories=X[1:, 1], entity_ids=ids[1:])
        with pytest.raises(ValueError, match="one entity"):
            model.performance_table(X, y, entity_ids=ids[1:])
