"""Checks for paired comparisons, calibration diagnostics and category shifts."""

import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score

from structured_linear.evaluation import (
    calibration_table,
    compare_models,
    monitor,
    plot_calibration,
)


def test_logit_offset_and_free_intercept_slope_are_distinct():
    # Two support points with exact event rates 20% and 80%.
    y = np.array([0] * 8 + [1] * 2 + [0] * 2 + [1] * 8)
    logits = logit(np.repeat([0.2, 0.8], 10))
    p = expit(0.7 + 0.5 * logits)
    table = calibration_table(y, p, n_bins=10)
    assert table["count"] == 20
    assert table["events"] == 10
    assert table["observed"] == 0.5
    assert table["calibration_intercept"] == pytest.approx(-0.7)
    assert table["calibration_slope"] == pytest.approx(2)
    assert [r["count"] for r in table["bins"]] == [10, 10]
    assert [r["observed"] for r in table["bins"]] == [0.2, 0.8]
    np.testing.assert_array_equal(p, expit(0.7 + 0.5 * logits))


@pytest.mark.parametrize("scores", [[0, 0, 0, 1], [0, 1, 1, 1]])
def test_quantile_bins_never_split_ties_or_create_empty_bins(scores):
    table = calibration_table([0, 1, 0, 1], scores, n_bins=2)
    assert [r["count"] for r in table["bins"]] == [scores.count(0), scores.count(1)]
    assert [r["mean_predicted"] for r in table["bins"]] == [0, 1]
    assert len(calibration_table([0, 1, 0, 1], scores, n_bins=1)["bins"]) == 1


def test_one_class_separation_constant_and_boundary_scores():
    row = compare_models([0, 0], {"base": [0.1, 0.3]}, n_resamples=10)[0]
    assert row["calibration_intercept"] is row["calibration_slope"] is None
    assert row["auc"] is row["intervals"]["auc"] is None
    assert row["valid_resamples"]["auc"] == 0
    assert row["log_loss"] == pytest.approx(-np.log([0.9, 0.7]).mean())
    assert row["brier"] == pytest.approx(0.05)
    for p in ([0, 1], [1, 0], [0.5, 0.5]):
        table = calibration_table([0, 1], p)
        assert np.isfinite(table["calibration_intercept"])
        assert table["calibration_slope"] is None


def test_binary_comparison_positive_class_and_paired_intervals():
    y = np.array(["bad", "good", "good", "bad", "good", "good"])
    events = y == "bad"
    p = np.array([0.8, 0.5, 0.1, 0.2, 0.3, 0.4])
    q = np.full(6, 0.5)
    scores = {"second": q, "baseline": p, "same": p.copy()}
    kwargs = {
        "positive_label": "bad",
        "reference": "baseline",
        "n_resamples": 20,
        "random_state": 5,
    }
    second, base, same = compare_models(y, scores, **kwargs)
    assert base["auc"] == roc_auc_score(events, p)
    assert base["events"] == 2
    assert second["differences"]["log_loss"] == pytest.approx(
        log_loss(events, q) - log_loss(events, p)
    )
    assert same["intervals"]["brier"] == (0.0, 0.0)
    assert same["intervals"]["auc"] == (0.0, 0.0)
    assert 0 < second["valid_resamples"]["auc"] < 20
    assert [second, base, same] == compare_models(y, scores, **kwargs)


def test_entity_resampling_includes_every_row_and_preserves_pairing():
    y = np.array([0, 1, 2, 1])
    err = np.array([2, 3, 4, 9])
    ref, model = compare_models(
        y,
        {"ref": y, "model": y + err},
        task="regression",
        groups=[1, 1, 1, 2],
        n_resamples=20,
        confidence=0.8,
        random_state=7,
    )
    assert ref["rmse"] == 0
    assert model["mae"] == np.mean(err)
    assert model["differences"]["rmse"] == pytest.approx(np.sqrt(np.mean(err**2)))
    draws = np.random.RandomState(7).randint(2, size=(20, 2))
    # Entity 1 contributes errors [2,3,4], entity 2 contributes [9].
    expected = [18 / (6 - 2 * draw.sum()) for draw in draws]
    np.testing.assert_allclose(
        model["intervals"]["mae"], np.quantile(expected, [0.1, 0.9])
    )


def test_strata_keep_first_seen_order_and_all_outcomes():
    y = ["no", "yes", "no", "yes", "no", "no"]
    scores = {"second": [0.8, 0.6, 0.1, 0.5, 0.9, 0.4], "first": [0.5] * 6}
    by = ["Z", 1, None, "Z", "1", 1]
    result = compare_models(y, scores, by=by, positive_label="yes", reference="first")
    assert [(r["group"], r["model"]) for r in result] == [
        (g, m) for g in ("Z", 1, None, "1") for m in scores
    ]
    assert [r["count"] for r in result[::2]] == [2, 2, 1, 1]
    assert [r["auc"] for r in result[::2]] == [0.0, 1.0, None, None]
    assert result[0]["differences"]["auc"] == -0.5
    assert result[2]["differences"]["auc"] == 0.5
    assert result[4]["events"] == 0
    assert "group" not in compare_models(y, scores, positive_label="yes")[0]


def test_stratum_entity_bootstrap_matches_positional_subset():
    y = np.arange(6)
    p = y + [2, 7, 3, 5, 4, 9]
    by = ["second", "first", "second", "first", "second", "second"]
    companies = np.array([100, 100, 100, 200, 100, 200])
    options = {"task": "regression", "random_state": 3, "n_resamples": 20}
    report = compare_models(y, {"A": y, "B": p}, by=by, groups=companies, **options)
    rows = [0, 2, 4, 5]
    subset = compare_models(
        y[rows], {"A": y[rows], "B": p[rows]}, groups=companies[rows], **options
    )
    assert report[:2] == [{"group": "second", **r} for r in subset]
    assert report[3]["mae"] == 6


def test_stratum_alignment_with_series_and_explicit_row_ids():
    pd = pytest.importorskip("pandas")
    ids = ["F", "L"]
    y = pd.Series([1, 0], index=ids)
    by = pd.Series(["a", "b"], index=ids)
    p = {"A": [0.8, 0.3]}
    with pytest.raises(ValueError, match="same order"):
        compare_models(y, p, by=by.iloc[::-1])
    with pytest.raises(ValueError, match="same order"):
        compare_models(y, p, by=by, row_ids=ids, prediction_ids={"A": ids[::-1]})
    assert compare_models(y, p, by=by)[0]["group"] == "a"


@pytest.mark.parametrize("by", [[1], [1, 2, 3], [1, np.nan], [[1], [2]]])
def test_bad_stratum_vectors_are_rejected(by):
    with pytest.raises(ValueError, match="by"):
        compare_models([1, 0], {"A": [0.5, 0.2]}, by=by)
    with pytest.raises(ValueError, match="groups"):
        compare_models([1, 0], {"A": [0.5, 0.2]}, by=[1, 2], groups=[0])


def test_explicit_row_ids_reject_permutation_or_duplicates():
    ids = ["a", "b", "c"]
    y = [0, 0, 1]
    p = {"A": [0.3, 0.8, 0.2]}
    assert compare_models(y, p, row_ids=ids, prediction_ids={"A": ids})[0]["count"] == 3
    with pytest.raises(ValueError, match="same order"):
        compare_models(y, p, row_ids=ids, prediction_ids={"A": ids[::-1]})
    with pytest.raises(ValueError, match="unique"):
        compare_models(y, p, row_ids=["a", "b", "a"], prediction_ids={"A": ids})
    with pytest.raises(ValueError, match="prediction_ids"):
        compare_models(y, p, row_ids=ids)


def test_indexes_are_checked_before_conversion():
    pd = pytest.importorskip("pandas")
    y = pd.Series([1, 0], index=["F", "L"])
    p = pd.Series([0.1, 0.8], index=["L", "F"])
    with pytest.raises(ValueError, match="same order"):
        compare_models(y, {"x": p})
    with pytest.raises(ValueError, match="same order"):
        calibration_table(y, p)
    with pytest.raises(ValueError, match="same order"):
        monitor(y, y, current_scores=p)
    assert compare_models(y, {"x": p.loc[y.index]})[0]["auc"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"predictions": {}},
        {"predictions": {"x": [0.1, 1.1]}},
        {"predictions": {"x": [np.nan, 0.6]}},
        {"predictions": {"x": [0.8]}},
        {"predictions": {"x": [[0.1, 0.9], [0.2, 0.8]]}},
        {"reference": "missing"},
        {"n_resamples": -1},
        {"groups": [1], "n_resamples": 2},
        {"confidence": 1.0},
        {"task": "auto"},
        {"positive_label": "bad"},
    ],
)
def test_bad_arguments(kwargs):
    kwargs.setdefault("predictions", {"x": [0.1, 0.8]})
    with pytest.raises(ValueError):
        compare_models([1, 0], **kwargs)


def test_category_shifts_and_calibration_changes():
    report = monitor(
        ["F", "F", "L", "L"],
        ["F", "F", "F", "H"],
        reference_scores=[0.1, 0.3, 0.7, 0.9],
        current_scores=[0.5] * 4,
        reference_y=[0, 0, 1, 1],
        current_y=[0, 0, 1, 0],
    )
    rows = {r["category"]: r for r in report["categories"]}
    assert rows["L"]["change"] == -0.5
    assert rows["H"]["unseen"]
    assert report["unseen_count"] == 1 and report["unseen_rate"] == 0.25
    assert report["total_variation"] == 0.5
    assert report["changes"]["mean_predicted"] == 0
    assert report["changes"]["observed"] == -0.25
    assert report["changes"]["calibration_intercept"] == pytest.approx(logit(0.25))
    assert report["changes"]["calibration_slope"] is None
    assert monitor([1], ["1"])["unseen_rate"] == 1
    assert (
        monitor(["A"], ["A"], current_scores=[0.2])["current"]["mean_predicted"] == 0.2
    )
    with pytest.raises(ValueError, match="scores"):
        monitor(["A"], ["A"], reference_y=[1])


def test_reliability_plot_counts_and_shared_diagonal():
    figure = pytest.importorskip("matplotlib.figure")
    ax = figure.Figure().subplots()
    y = [0, 0, 1, 1]
    assert plot_calibration(y, [0.2, 0.2, 0.2, 0.8], ax=ax, label="A") is ax
    plot_calibration(y, [0.5] * 4, ax=ax, label="B", show_counts=False)
    assert len(ax.lines) == 3
    assert [t.get_text() for t in ax.texts] == ["3", "1"]
    assert ax.get_legend_handles_labels()[1] == ["A", "B"]
    np.testing.assert_allclose(ax.lines[1].get_xdata(), [0.2, 0.8])
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [1 / 3, 1])
