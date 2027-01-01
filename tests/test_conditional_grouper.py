import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from structured_linear.groupers import (
    ConditionalEffectGrouper,
    group_conditional_effects,
)


def crossed(task):
    labels = np.repeat(["A", "B", "C", "D"], 60)
    x = np.tile(np.repeat([-1.0, 0.0, 1.0], 20), 4)
    if task == "regression":
        y = np.repeat([2, -2, 2, -2], 60) + x * np.repeat([1, 1, -1, -1], 60)
    else:
        counts = [7, 15, 19, 1, 5, 13, 19, 15, 7, 13, 5, 1]
        event = np.concatenate([np.arange(20) < n for n in counts])
        y = np.where(event, "yes", "no")
    return np.column_stack((x, labels)), y


@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize(
    "mode, expected",
    [
        ("slopes", [0, 0, 1, 1]),
        ("intercepts", [0, 1, 0, 1]),
        ("full", [0, 1, 2, 3]),
    ],
)
def test_crossed_groups(task, mode, expected):
    X, y = crossed(task)
    # A and E have identical equations, so full mode should merge them too.
    X = np.vstack((X, np.column_stack((X[:60, 0], ["E"] * 60))))
    y = np.concatenate((y, y[:60]))
    fitted = ConditionalEffectGrouper(n_groups=len(set(expected)), mode=mode).fit(X, y)
    assert fitted.task_ == task
    if task == "classification":
        np.testing.assert_array_equal(fitted.classes_, ["no", "yes"])
    assert fitted.category_map_ == dict(zip("ABCDE", expected + [0]))
    report = fitted.grouping_report_
    assert report["category_counts"] == dict.fromkeys("ABCDE", 60)
    assert report["selected_group_count"] == len(set(expected))
    assert report["overlap"] is None
    assert fitted.merge_table()[0]["cost"] == pytest.approx(0, abs=1e-10)
    assert [r["status"] for r in report["pilots"]] == ["estimated"] * 5


@pytest.mark.parametrize("mode", ["full", "slopes", "intercepts"])
def test_ward_report_matches_reference_predictions_at_every_step(mode):
    # Unequal category counts and correlated predictors with different ranges.
    x = np.arange(20.0)
    X = np.column_stack((x, x**2))
    labels = np.repeat(["A", "B", "C", "D"], [3, 5, 8, 4])
    y = np.sin(x) + np.repeat([5.0, 0, 8, 1], [3, 5, 8, 4])
    anchor = np.array([4.5, 30])
    mapping, report = group_conditional_effects(
        X, y, labels, n_groups=1, mode=mode, anchor=anchor, return_report=True
    )
    assert mapping == dict.fromkeys("ABCD", 0)
    profiles = {}
    counts = report["category_counts"]
    for row in report["pilots"]:
        predictions = row["intercept"] + (X - anchor) @ row["slopes"]
        if mode == "intercepts":
            predictions = np.array([row["intercept"]])
        elif mode == "slopes":
            predictions -= predictions.mean()
        profiles[row["category"]] = predictions

    def summary(members):
        weights = [counts[label] for label in members]
        centroid = np.average(
            [profiles[label] for label in members], weights=weights, axis=0
        )
        return sum(weights), centroid

    active = [(label,) for label in counts]
    for merge in report["merges"]:
        candidates = []
        for i, a in enumerate(active):
            na, pa = summary(a)
            for b in active[i + 1 :]:
                nb, pb = summary(b)
                cost = na * nb / (na + nb) * np.mean((pa - pb) ** 2)
                candidates.append((cost, a, b))
        cost, a, b = min(candidates)
        assert merge["cost"] == pytest.approx(cost)
        assert {tuple(merge["left"]), tuple(merge["right"])} == {a, b}
        active.remove(a)
        active.remove(b)
        active.append(tuple(sorted(a + b)))
        assert merge["group_count_after"] == len(active)
    assert len(active) == 1


@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("mode", ["full", "slopes", "intercepts"])
def test_common_rescaling_and_translation_preserve_paths(task, mode):
    X, y = crossed(task)
    # Remove one category to avoid pairs with tied costs.
    X, y = X[:180], y[:180]
    x = X[:, :1].astype(float)
    kwargs = dict(n_groups=1, mode=mode, return_report=True)
    _, original = group_conditional_effects(x, y, X[:, 1], anchor=[0.35], **kwargs)
    _, shifted = group_conditional_effects(
        10 * x + 7, y, X[:, 1], anchor=[10.5], **kwargs
    )
    for left, right in zip(original["merges"], shifted["merges"]):
        assert left["left"] == right["left"]
        assert left["right"] == right["right"]
        assert left["cost"] == pytest.approx(right["cost"], abs=1e-10)


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize("alpha", [0.25, 4.0])
def test_logistic_pilot_penalty_preserves_grouping_and_scores(alpha):
    X, y = crossed("classification")
    anchor = np.array([0.35])
    fitted = ConditionalEffectGrouper(
        n_groups=2, mode="slopes", alpha=alpha, anchor=anchor
    ).fit(X, y)
    assert fitted.category_map_ == {"A": 0, "B": 0, "C": 1, "D": 1}

    # A unit L2 penalty on x / sqrt(alpha) gives the same logits without
    # relying on either spelling of the logistic regularization parameter.
    x = X[:, :1].astype(float)
    z = StandardScaler().fit_transform(x) / np.sqrt(alpha)
    for pilot in fitted.grouping_report_["pilots"]:
        mask = X[:, 1] == pilot["category"]
        reference = LogisticRegression(tol=1e-10).fit(z[mask], y[mask])
        scores = pilot["intercept"] + (x - anchor) @ pilot["slopes"]
        np.testing.assert_allclose(scores, reference.decision_function(z), atol=1e-6)


def test_refit_and_explicit_regression_on_binary_target():
    X, y = crossed("classification")
    grouper = ConditionalEffectGrouper(n_groups=2).fit(X, y)
    grouper.set_params(task="regression").fit(X, (y == "yes").astype(int))
    assert grouper.task_ == "regression"
    assert not hasattr(grouper, "classes_")


def test_single_class_default_error_and_pooled_training_only_pilot():
    X, y = crossed("classification")
    y[:60] = "no"
    grouper = ConditionalEffectGrouper(n_groups=2)
    with pytest.raises(ValueError, match="'A' contains a single class"):
        grouper.fit(X, y)
    grouper.set_params(on_single_class="pooled").fit(X, y)
    pilot = grouper.grouping_report_["pilots"][0]
    assert pilot["status"] == "pooled_single_class"
    assert pilot["events"] == 0
    z = StandardScaler().fit_transform(X[:, :1].astype(float))
    pooled = LogisticRegression(tol=1e-8).fit(z, y)
    pred = X[:, :1].astype(float) @ pilot["slopes"] + pilot["intercept"]
    np.testing.assert_allclose(pred, pooled.decision_function(z))


def test_grouper_handles_one_row_and_rank_deficient_designs_explicitly():
    X = [[1, 1, "rare"], [1, 1, "many"], [2, 2, "many"], [3, 3, "many"]]
    report = ConditionalEffectGrouper(n_groups=1).fit(X, [1, 2, 2, 3]).grouping_report_
    assert [r["rank"] for r in report["pilots"]] == [0, 1]
    assert {r["status"] for r in report["pilots"]} == {"ridge_rank_deficient"}
    assert np.isfinite(report["merges"][0]["cost"])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_groups": 0}, "positive integer"),
        ({"n_groups": 5}, "cannot exceed"),
        ({"mode": "offset"}, "mode"),
        ({"anchor": [0.0, 0.0]}, "anchor"),
        ({"anchor": [np.nan]}, "anchor"),
        ({"on_single_class": "skip"}, "on_single_class"),
        ({"alpha": True}, "alpha"),
        ({"alpha": 0}, "alpha"),
        ({"alpha": np.inf}, "alpha"),
        ({"task": "classification"}, "exactly two class"),
    ],
)
def test_bad_options(kwargs, message):
    X, y = crossed("regression")
    with pytest.raises(ValueError, match=message):
        ConditionalEffectGrouper(n_groups=2).set_params(**kwargs).fit(X, y)


def test_pipeline_fold_learning_and_unseen_category():
    X, y = crossed("regression")
    labels = X[:, 1]
    grouper = ConditionalEffectGrouper(n_groups=2)
    with pytest.raises(NotFittedError):
        grouper.transform(X)
    with pytest.raises(ValueError, match="Unknown category"):
        clone(grouper).fit(X, y).transform([[0, "new"]])
    pipeline = make_pipeline(
        grouper.set_params(handle_unknown="use_encoded_value", unknown_value=-9),
        LinearRegression(),
    )
    cv = GroupKFold(n_splits=4)
    results = cross_validate(
        pipeline, X, y, groups=labels, cv=cv, return_estimator=True, error_score="raise"
    )
    for (train, test), fit in zip(cv.split(X, y, labels), results["estimator"]):
        assert set(fit[0].category_map_) == set(labels[train])
        np.testing.assert_array_equal(fit[0].transform(X[test])[:, 1], -9)
    assert not hasattr(grouper, "category_map_")


def test_named_column_and_output_names():
    pd = pytest.importorskip("pandas")
    X, y = crossed("regression")
    frame = pd.DataFrame({"sector": X[:, 1], "revenue": X[:, 0].astype(float)})
    model = ConditionalEffectGrouper(
        n_groups=2, category_feature="sector", keep_original=True
    )
    output = model.set_output(transform="pandas").fit_transform(frame, y)
    assert list(output.columns) == ["sector", "revenue", "sector_group"]
    np.testing.assert_array_equal(output["sector"], X[:, 1])
