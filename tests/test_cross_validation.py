"""Paired selection and out-of-fold predictions on development rows."""

import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.tree import DecisionTreeRegressor

from structured_linear import (
    ConsensusGroups,
    FixedGrouper,
    GroupedModel,
    Pliable,
    cross_validate_models,
    select_by_cv,
)


def records(model, losses=(0.2, 0.2), df=(2, 4), maps=None):
    if maps is None:
        maps = ({}, {})
    return [
        {
            "model": model,
            "fold": i,
            "n": n,
            "loss": loss,
            "effective_df": d,
            "maps": grouping,
        }
        for i, (n, loss, d, grouping) in enumerate(zip((1, 9), losses, df, maps))
    ]


def test_weighted_loss_filters_then_tolerance_and_complexity():
    # The crossed partition has ARI -0.5. Equality at the threshold is allowed.
    maps = ({"x": dict(enumerate("aabb"))}, {"x": dict(enumerate("abab"))})
    rows = (
        records("unstable", (0.01, 0.01), maps=maps)
        + records("complex", (0.8, 0.1), (12, 14))[::-1]
        + records("simple", (0.21, 0.21))
        + records("failed", (0, 0))
    )
    rows[-1]["converged"] = False
    result = select_by_cv(iter(rows), min_stability=0.1, loss_tolerance=0.05)
    assert result["loss_winner"] == "unstable"
    assert result["selected"] == "simple"
    unstable, fit, simple, failed = result["summary"]
    assert unstable["stability"] == -0.5
    assert not unstable["eligible"] and not failed["converged"]
    assert not failed["shortlisted"] and not unstable["shortlisted"]
    assert fit["loss"] == pytest.approx(0.17) and fit["n"] == 10
    assert fit["shortlisted"] and simple["shortlisted"]
    assert simple["effective_df"] == 3 and simple["stability"] is None
    assert select_by_cv(rows, min_stability=0)["selected"] == "complex"
    assert select_by_cv(rows, min_stability=-0.5)["selected"] == "unstable"
    rejected = select_by_cv(rows[-2:])
    assert rejected["loss_winner"] is rejected["selected"] is None


def test_ari_relabeling_common_support_and_undefined_partitions():
    left = {"a": 0, "b": 0, "c": 1, "d": 1, "x": 1}
    right = {"y": 2, "c": 7, "a": 9, "b": 9, "d": 7}
    maps = ({"s": left, "t": left}, {"s": right, "t": dict(enumerate("abba"))})
    rows = records("vary", maps=maps)
    result = select_by_cv(rows, min_stability=-1)
    summary = result["summary"][0]
    assert summary["by_feature"]["s"] == {
        "mean_ari": 1.0,
        "comparisons": 1,
        "min_common": 4,
        "max_common": 4,
    }
    assert summary["by_feature"]["t"]["comparisons"] == 0
    assert summary["stability"] is None and not summary["eligible"]
    assert result["selected"] is None and select_by_cv(rows)["selected"] == "vary"
    maps[1]["t"] = dict(zip("abcd", (2, 3, 2, 3)))
    assert select_by_cv(rows)["summary"][0]["stability"] == 0.25


def test_ari_keeps_numeric_and_string_group_ids_distinct():
    # Coercion to strings would falsely report identical partitions.
    distinct = {"x": dict(enumerate((0, "0", 1, "1")))}
    pairs = {"x": dict(enumerate((0, 0, 1, 1)))}
    result = select_by_cv(records("m", maps=(distinct, pairs)), min_stability=0.1)
    assert result["summary"][0]["stability"] == 0
    assert result["selected"] is None


def test_missing_edf_and_ties_preserve_loss_then_input_order():
    rows = records("first") + records("second", df=(1, 1))
    assert select_by_cv(rows)["selected"] == "second"
    rows += records("third", (0.21, 0.21), (None, 5))
    # Missing EDF outside tolerance makes no difference. Inside, use loss only.
    assert select_by_cv(rows)["selected"] == "second"
    assert select_by_cv(rows, loss_tolerance=0.02)["selected"] == "first"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"fold": 1, "n": 9}, "Duplicate"),
        ({"n": 7}, "matched"),
        ({"loss": np.nan}, "loss"),
        ({"effective_df": -1}, "effective_df"),
        ({"converged": "yes"}, "boolean"),
        ({"maps": {"x": {}}}, "same map keys"),
        ({"maps": {"x": []}}, "category maps"),
    ],
)
def test_invalid_or_unpaired_folds(change, message):
    rows = records("a") + records("b")
    rows[2].update(change)
    with pytest.raises(ValueError, match=message):
        select_by_cv(rows)


def test_missing_folds_and_invalid_thresholds():
    rows = records("a") + records("b")
    with pytest.raises(ValueError, match="same folds"):
        select_by_cv(rows[:-1])
    with pytest.raises(ValueError, match="two assessment"):
        select_by_cv(rows[:1])
    with pytest.raises(ValueError, match="loss_tolerance"):
        select_by_cv(rows, loss_tolerance=True)
    with pytest.raises(ValueError, match="min_stability"):
        select_by_cv(rows, min_stability=1.01)


@pytest.fixture
def sample():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(42)
    x = rng.normal(size=80)
    sector = np.arange(80) % 4
    sector[48:64], sector[64:] = 4, 5
    index = np.arange(len(x)) * 3 + 1
    X = pd.DataFrame({"value": x, "sector": sector}, index=index)
    y = pd.Series(x * np.where(sector < 2, 1, -1) + rng.normal(size=80), index=index)
    firms = pd.Series(np.arange(len(x)) // 2, index=index)
    return X, y, firms


def test_paired_grouped_regression_and_fixed_map_exemption(sample):
    X, y, firms = sample
    templates = {
        "fixed": Pliable(
            category_feature="sector",
            grouper=FixedGrouper({k: k // 2 for k in range(6)}),
            alpha=0.03,
        ),
        "shared": Pliable(category_feature="sector", slope_groups={}, alpha=0.03),
    }
    cv = GroupKFold(3)
    result = cross_validate_models(
        templates, X, y, cv=cv, groups=firms, min_stability=1
    )
    assert result["metric"] == "mean_squared_error"
    assert len(result["folds"]) == 6 and all(not row["maps"] for row in result["folds"])
    for r in result["summary"]:
        template = templates[r["model"]]
        assert not hasattr(template, "estimator_")
        oof = result["oof"][r["model"]]
        for train, hold in cv.split(X, y, firms):
            fitted = clone(template).fit(X.iloc[train], y.iloc[train])
            np.testing.assert_allclose(oof[hold], fitted.predict(X.iloc[hold]))
        assert r["eligible"] and r["loss"] == pytest.approx(np.mean((oof - y) ** 2))
    assert (
        result["selected"] == select_by_cv(result["folds"], min_stability=1)["selected"]
    )


def test_optional_edf_for_grouped_models_using_fallback_or_trees(sample):
    X, y, firms = sample
    models = {
        "pooled": GroupedModel(Ridge(), min_samples=20),
        "tree": GroupedModel(DecisionTreeRegressor(max_depth=2, random_state=1)),
    }
    result = cross_validate_models(
        models, X, y, cv=GroupKFold(3), groups=firms, compute_edf=False
    )
    assert all(r["effective_df"] is None for r in result["folds"] + result["summary"])
    losses = {name: np.mean((y - pred) ** 2) for name, pred in result["oof"].items()}
    assert all(np.isfinite(pred).all() for pred in result["oof"].values())
    assert result["selected"] == min(losses, key=losses.get)
    assert all(not hasattr(model, "models_") for model in models.values())


def test_local_solver_warnings_exclude_candidate_and_respect_filters():
    x = np.arange(80)
    X = np.column_stack([x, np.sin(x), x % 2])
    y = (x % 7 < 3).astype(int)
    models = {"local": GroupedModel(LogisticRegression(max_iter=1))}

    with pytest.warns(ConvergenceWarning):
        result = cross_validate_models(models, X, y, cv=KFold(2))
    assert result["selected"] is result["loss_winner"] is None
    assert all(not row["converged"] for row in result["folds"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        ignored = cross_validate_models(models, X, y, cv=KFold(2), compute_edf=False)
        assert not ignored["summary"][0]["eligible"]
        warnings.simplefilter("error", ConvergenceWarning)
        with pytest.raises(ConvergenceWarning):
            cross_validate_models(models, X, y, cv=KFold(2))


@pytest.mark.parametrize("as_sequence", [list, tuple])
def test_mixed_row_sequences_keep_distinct_category_types(as_sequence):
    X = as_sequence([i / 4, [1, "1", "b", "c"][i % 4]] for i in range(80))
    y = np.arange(80) / 20
    model = Pliable(category_feature=1, slope_groups={0: 2})
    result = cross_validate_models({"m": model}, X, y, cv=KFold(2))
    direct = clone(model).fit(X[:40], y[:40])
    assert result["folds"][1]["maps"][0] == direct.slope_maps_[0]
    assert set(direct.slope_maps_[0]) == {1, "1", "b", "c"}
    np.testing.assert_allclose(result["oof"]["m"][40:], direct.predict(X[40:]))


def test_binary_time_folds_learn_maps_only_on_earlier_rows(sample):
    X, y, firms = sample
    labels = np.where(y > 0, "yes", "no")
    labels[64:] = "yes"  # single-class assessment is valid
    t = np.arange(len(y))
    windows = [(t < 48, (t >= 48) & (t < 64)), (t < 64, t >= 64)]
    model = Pliable(
        category_feature="sector",
        slope_groups={"value": ConsensusGroups(2, n_resamples=3, random_state=4)},
        handle_unknown="shared",
        intercept_penalty=0.02,
        alpha=0.01,
    )
    result = cross_validate_models(
        {"m": model}, X, labels, cv=iter(windows), groups=firms
    )
    assert result["metric"] == "log_loss"
    assert not hasattr(model, "estimator_")
    oof = result["oof"]["m"]
    assert np.isnan(oof[:48]).all()
    for (train, hold), record in zip(windows, result["folds"]):
        fresh = clone(model).fit(X[train], labels[train])
        assert record["maps"]["value"] == fresh.slope_maps_["value"]
        assert set(record["maps"]["value"]) == set(X.sector[train])
        assert record["effective_df"] == pytest.approx(
            fresh.effective_degrees_of_freedom(X[train], labels[train])
        )
        np.testing.assert_allclose(oof[hold], fresh.predict_proba(X[hold])[:, 1])
    p = oof[48:]
    expected = -np.log(np.where(labels[48:] == "yes", p, 1 - p)).mean()
    assert result["summary"][0]["loss"] == pytest.approx(expected)


def test_index_alignment_and_entity_guards(sample):
    X, y, firms = sample
    models = {"m": Pliable(category_feature="sector")}
    cv = [(np.arange(48), np.arange(48, 64))]
    for a, b in ((y.iloc[::-1], firms), (y, firms.iloc[::-1])):
        with pytest.raises(ValueError, match="same order"):
            cross_validate_models(models, X, a, cv=cv, groups=b)
    with pytest.raises(ValueError, match="both sides"):
        cross_validate_models(models, X, y, cv=cv, groups=np.arange(len(y)) % 10)
    with pytest.raises(ValueError, match="per observation"):
        cross_validate_models(models, X, y, cv=cv, groups=np.arange(12))


@pytest.mark.parametrize(
    "train,hold",
    [
        ([0, 0], [1]),
        ([0], []),
        ([0], [-1]),
        ([0], [80]),
        ([0], [True, False]),
        ([0], [0, 1]),
    ],
)
def test_invalid_or_leaking_indices(sample, train, hold):
    X, y, _ = sample
    with pytest.raises(ValueError, match="indices|Overlapping"):
        cross_validate_models({"m": Pliable()}, X, y, cv=[(train, hold)])


def test_repeated_assessment_and_mixed_tasks_are_rejected(sample):
    X, y, _ = sample
    labels = (y > 0).astype(int)
    folds = [(np.arange(32), np.arange(32, 48))] * 2
    with pytest.raises(ValueError, match="repeated assessment"):
        cross_validate_models({"m": Pliable()}, X, y, cv=folds)
    with pytest.raises(ValueError, match="same task"):
        cross_validate_models(
            {"binary": Pliable(), "numeric": Pliable(task="regression")},
            X,
            labels,
            cv=folds,
        )
