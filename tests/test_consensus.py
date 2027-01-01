"""Resampled variable-specific groups and reusable partitions."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold, cross_validate

from structured_linear import (
    ConsensusGroups,
    FixedGrouper,
    Pliable,
    Spline,
    consensus_map,
)
from structured_linear.models import _slope_groups


def test_consensus_counts_votes_without_comparing_group_ids():
    maps = [
        {"A": 0, "B": 0, "C": 1, "D": 1},
        {"D": "left", "C": "left", "B": "right", "A": "right"},
        {"C": 7, "B": 8, "D": 8, "A": 7},
    ]
    mapping, report = consensus_map(iter(maps), n_groups=2, return_report=True)
    assert mapping == maps[0] == consensus_map(maps[::-1], n_groups=2)
    assert report["groups"] == [["A", "B"], ["C", "D"]]
    assert report["categories"] == list("ABCD")
    assert report["selection"] == "consensus" and report["n_resamples"] == 3
    assert report["mean_ari"] == pytest.approx(0.5)
    counts = np.array([[3, 2, 1, 0], [2, 3, 0, 1], [1, 0, 3, 2], [0, 1, 2, 3]])
    np.testing.assert_array_equal(report["co_membership_counts"], counts)
    np.testing.assert_allclose(report["co_membership"], counts / 3)
    assert [row["cost"] for row in report["merges"]] == pytest.approx([1 / 3] * 2)
    x = np.array(list("ABCD"), dtype=object).reshape(-1, 1)
    np.testing.assert_array_equal(
        FixedGrouper(mapping).fit_transform(x).ravel(), [0, 0, 1, 1]
    )


def test_tied_distances_yield_exact_count_even_with_mixed_categories():
    labels = [1, "B", 3, "D"]
    maps = [dict.fromkeys(labels, 0), dict.fromkeys(labels[::-1], 10)]
    for k in range(1, 5):
        result = consensus_map(maps, n_groups=k)
        assert set(result.values()) == set(range(k))
        assert result == consensus_map(reversed(maps), n_groups=k)
    assert consensus_map([{"A": 1}, {"A": 2}], n_groups=1) == {"A": 0}


@pytest.mark.parametrize(
    "maps, k",
    [
        ([], 1),
        ([{"A": 0}], 1),
        ([{"A": 0}, {}], 1),
        ([{"A": 1}, {"A": 1, "B": 1}], 1),
        ([{"A": 1}, {"B": 1}], 1),
        ([{"A": 1}, {"A": np.nan}], 1),
        ([{np.inf: 1}, {np.inf: 1}], 1),
        ([{"A": 1}, {"A": 2}], 2),
        ([{"A": 1}, {"A": 2}], False),
    ],
)
def test_incomplete_or_invalid_maps_raise(maps, k):
    with pytest.raises(ValueError):
        consensus_map(maps, n_groups=k)


@pytest.mark.parametrize(
    "params",
    [
        {"n_groups": 0},
        {"n_groups": True},
        {"n_groups": 2, "n_resamples": 1},
        {"n_groups": 2, "n_resamples": 2.5},
        {"n_groups": 2, "random_state": -1},
        {"n_groups": 2, "random_state": True},
    ],
)
def test_invalid_resampling_settings(params):
    with pytest.raises(ValueError):
        ConsensusGroups(**params)


def dataset():
    rng = np.random.default_rng(16)
    labels = np.repeat(list("ABCD"), [52, 50, 49, 48])
    x, z, w = rng.normal(size=(3, len(labels)))
    y = np.where(labels < "C", x, -x) + np.where(np.isin(labels, ["A", "C"]), z, -z)
    y += 0.1 * w + rng.normal(size=len(y)) * 0.4
    X = np.empty((len(x), 4), dtype=object)
    X[:, 0], X[:, 1], X[:, 2], X[:, 3] = x, labels, z, w
    return X, y


def test_each_resampled_pilot_serves_multiple_slope_blocks(monkeypatch):
    x, y = dataset()
    config = ConsensusGroups(2, n_resamples=6, random_state=8)
    with pytest.raises(FrozenInstanceError):
        config.random_state = 1
    original = _slope_groups._pilots
    calls = []

    def spy(X, y, labels, codes, *args):
        calls.append(np.bincount(codes).tolist())
        assert X.shape == (len(y), 3)
        return original(X, y, labels, codes, *args)

    monkeypatch.setattr(_slope_groups, "_pilots", spy)
    model = Pliable(
        category_feature=1,
        slope_groups={0: config, (2, 3): config},
        alpha=0.01,
    ).fit(x, y)
    assert calls == [[52, 50, 49, 48]] * 6
    assert model.slope_maps_[0] == dict(zip("ABCD", [0, 0, 1, 1]))
    assert model.slope_maps_[2] == dict(zip("ABCD", [0, 1, 0, 1]))
    assert model.slope_maps_[2] == model.slope_maps_[3]
    assert model.slope_reports_[2]["predictors"] == [2, 3]
    assert model.slope_reports_[0]["category_counts"] == dict(zip("ABCD", calls[0]))
    assert model.slope_reports_[0] == clone(model).fit(x, y).slope_reports_[0]


def test_consensus_matches_repeated_integer_maps_and_mixes_with_fixed_counts():
    x, y = dataset()
    y = np.random.default_rng(0).normal(size=len(y))
    config = ConsensusGroups(2, n_resamples=7, random_state=10)
    kwargs = {"category_feature": 1, "alpha": 0.01}
    fit = Pliable(**kwargs, slope_groups={0: config, 2: 3}).fit(x, y)
    rng = np.random.default_rng(10)
    reference = []
    strata = [np.flatnonzero(x[:, 1] == label) for label in "ABCD"]
    for _ in range(7):
        sample = np.concatenate([rng.choice(rows, size=len(rows)) for rows in strata])
        draw = Pliable(**kwargs, slope_groups={0: 2}).fit(x[sample], y[sample])
        reference.append(draw.slope_maps_[0])
    mapping, report = consensus_map(reference, n_groups=2, return_report=True)
    assert fit.slope_maps_[0] == mapping
    assert report["co_membership"] == fit.slope_reports_[0]["co_membership"]
    agreement = [
        adjusted_rand_score([mapping[c] for c in "ABCD"], [m[c] for c in "ABCD"])
        for m in reference
    ]
    assert fit.slope_reports_[0]["mean_ari"] == pytest.approx(np.mean(agreement))
    fixed = Pliable(**kwargs, slope_groups={2: 3}).fit(x, y)
    assert fit.slope_reports_[2] == fixed.slope_reports_[2]
    assert fit.slope_maps_[3] == dict.fromkeys("ABCD", 0)


def test_classification_fallback_and_spline_block_stay_fold_local():
    import pandas as pd

    x, y = dataset()
    x[::9, 0] = np.nan
    frame = pd.DataFrame(x, columns=["income", "sector", "rate", "age"])
    target = np.where((y > 0) & (x[:, 1] != "D"), "yes", "no")
    model = Pliable(
        category_feature="sector",
        intercepts="category",
        intercept_penalty=0.01,
        slope_groups={"income": ConsensusGroups(2, n_resamples=3, random_state=17)},
        splines={"income": Spline()},
        alpha=0.01,
        handle_unknown="shared",
    )
    labels = frame["sector"].to_numpy()
    cv = GroupKFold(4)
    cv_result = cross_validate(
        model,
        frame,
        target,
        groups=labels,
        cv=cv,
        return_estimator=True,
        error_score="raise",
    )
    for (train, test), fit in zip(
        cv.split(frame, target, labels), cv_result["estimator"]
    ):
        report = fit.slope_reports_["income"]
        assert set(report["categories"]) == set(labels[train])
        if "D" in labels[train]:
            assert report["pooled_counts"]["D"] == 3
        assert set(fit.slope_maps_["income"].values()) == {0, 1}
        width = fit.splines_["income"].n_features_out_ - 1
        for row in fit.effect_table():
            code = fit.slope_maps_["income"][row["category"]]
            assert row["slope_groups"] == [code] * width + [0, 0, 0]
        assert np.isfinite(fit.predict_proba(frame.iloc[test])).all()
        weighted = clone(model).fit(
            frame, target, sample_weight=(labels != labels[test[0]])
        )
        assert weighted.slope_reports_ == fit.slope_reports_


def test_degenerate_draw_is_redrawn_and_trivial_blocks_are_shared():
    X, y = dataset()
    y[:] = 0
    y[0] = 1
    model = Pliable(
        task="classification",
        category_feature=1,
        slope_groups={
            0: ConsensusGroups(2, n_resamples=10, random_state=10),
            2: ConsensusGroups(1),
        },
        alpha=0.05,
        intercept_penalty=0.01,
    ).fit(X, y)
    report = model.slope_reports_[0]
    assert report["n_resamples"] == 10 and report["redraws"] > 0
    assert report["pooled_counts"] == {"A": 0, "B": 10, "C": 10, "D": 10}
    assert model.slope_maps_[2] == dict.fromkeys("ABCD", 0)
    assert 2 not in model.slope_reports_


def test_predictor_report_roundtrip_preserves_category_types(tmp_path):
    from structured_linear import load_maps, save_maps

    x = np.column_stack([np.arange(24) % 5, np.arange(24) % 3])
    y = np.arange(24, dtype=float)
    model = Pliable(
        category_feature=1,
        slope_groups={0: ConsensusGroups(2, n_resamples=3, random_state=10)},
    ).fit(x, y)
    path = tmp_path / "maps.json"
    save_maps(model.slope_maps_, path, reports=model.slope_reports_)
    m, reports = load_maps(path, return_reports=True)
    assert m == model.slope_maps_ and reports == model.slope_reports_
    assert set(reports[0]["pooled_counts"]) == {0, 1, 2}


def test_complete_consensus_map_saves_without_inventing_counts(tmp_path):
    from structured_linear import load_maps, save_maps

    votes = [{1: 0, "1": 1, 2: 1}, {1: "x", "1": "y", 2: "y"}]
    mapping, report = consensus_map(votes, n_groups=2, return_report=True)
    path = tmp_path / "consensus.json"
    save_maps({"x": mapping}, path, reports={"x": report})
    m, reports = load_maps(path, return_reports=True)
    assert m["x"] == mapping and reports["x"] == report
    assert reports["x"]["category_counts"] == {}
    report["categories"] = [1, 2, 2]
    with pytest.raises(ValueError, match="Consensus categories"):
        save_maps({"x": mapping}, path, reports={"x": report})
