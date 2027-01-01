"""Training support constraints on joint Pliable slope groups."""

from itertools import product

import numpy as np
import pytest
from sklearn.base import clone

from structured_linear import JointGroups, Pliable, load_maps, save_maps


def _data():
    # Orthogonal predictors in each category, with 8, 12, 16 and 20 rows.
    X = np.empty((56, 3), dtype=object)
    X[:, :2] = np.tile(list(product((-1, 1), repeat=2)), (14, 1))
    X[:, 2] = np.repeat(list("ABCD"), [8, 12, 16, 20])
    x = X[:, 0].astype(float)
    y = np.repeat([10.0, 0.1, 1.0, 2.0], [8, 12, 16, 20]) * x
    # A has two events on the negative side of x. B, C and D have
    # six, eight and ten events respectively, all on the positive side.
    labels = np.where(
        np.where(X[:, 2] == "A", np.arange(len(X)) < 2, x > 0), "yes", "no"
    )
    return X, y, labels


def _model(**options):
    return Pliable(
        category_feature=2,
        slope_groups={(0, 1): JointGroups(2, weights=(1, 0), **options)},
        intercept_penalty=0.01,
        alpha=0.01,
    )


def _check_groups(fit, expected, moved):
    report = fit.slope_reports_[0]
    assert report == fit.slope_reports_[1]
    mapping = fit.slope_maps_[0]
    assert mapping == fit.slope_maps_[1]
    assert set(mapping) == set("ABCD")
    assert {frozenset(g) for g in report["groups"]} == {frozenset(g) for g in expected}
    support = report["support"]
    assert support["moved"] == moved
    for i, group in enumerate(report["groups"]):
        assert all(mapping[c] == i for c in group)
        assert support["counts"][i] == sum(report["category_counts"][c] for c in group)
    return support


def test_nonbinding_support_preserves_ward_fit():
    X, y, _ = _data()
    reference = _model().fit(X, y)
    fit = _model(min_group_size=8).fit(X, y)
    assert fit.slope_maps_ == reference.slope_maps_
    assert fit.slope_reports_[0]["merges"] == reference.slope_reports_[0]["merges"]
    np.testing.assert_array_equal(fit.predict(X), reference.predict(X))
    support = _check_groups(fit, ["A", "BCD"], moved=0)
    assert support["events"] is None


@pytest.mark.parametrize(
    "options,minimum,expected,moved",
    [
        # A is isolated by Ward. Even 15% requires ceil(0.15 * 56) = 9 rows.
        ({"min_group_fraction": 0.15}, 9, ["AB", "CD"], 12),
        ({"min_group_fraction": 0.40, "min_group_size": 9}, 23, ["AC", "BD"], 16),
        ({"min_group_fraction": 0.15, "min_group_size": 25}, 25, ["AD", "BC"], 20),
        # B and C both violate the distance limit with A. Only D can move.
        ({"min_group_size": 9, "max_difference": 7.5}, 9, ["AD", "BC"], 20),
    ],
)
def test_smallest_whole_category_reassignment(options, minimum, expected, moved):
    X, y, _ = _data()
    fit = _model(**options).fit(X, y)
    support = _check_groups(fit, expected, moved)
    assert support["min_group_size"] == minimum
    assert min(support["counts"]) >= minimum
    report = fit.slope_reports_[0]
    # The report covers the final groups, including the formerly isolated A.
    difference = report["variables"][0]["largest_difference"]
    assert 6 < difference <= options.get("max_difference", np.inf)
    assert sum(m["cost"] for m in report["merges"]) == pytest.approx(
        sum(v["cost"] for v in report["variables"])
    )


def test_events_follow_positive_label_and_ignore_weight_magnitude(tmp_path):
    X, _, labels = _data()
    # Neither a large weight on A's two events nor three zero-weight
    # copies of the first event can meet the five-event minimum.
    weights = np.where(X[:, 2] == "A", 10.0, 1.0)
    model = _model(min_group_events=5, min_group_size=8)
    fit = clone(model).fit(
        np.vstack((X, X[[0, 0, 0]])),
        np.r_[labels, labels[[0, 0, 0]]],
        sample_weight=np.r_[weights, 0, 0, 0],
    )
    np.testing.assert_array_equal(fit.classes_, ["no", "yes"])
    support = _check_groups(fit, ["AB", "CD"], moved=12)
    assert support["min_group_events"] == 5
    assert sum(support["counts"]) == 56
    for i, group in enumerate(fit.slope_reports_[0]["groups"]):
        assert support["events"][i] == np.sum(
            np.isin(X[:, 2], group) & (labels == "yes")
        )
    assert sorted(support["events"]) == [8, 18]
    path = tmp_path / "joint.json"
    save_maps(fit.slope_maps_, path, reports=fit.slope_reports_)
    maps, reports = load_maps(path, return_reports=True)
    assert maps == fit.slope_maps_
    assert reports[0]["support"] == support


@pytest.mark.parametrize("policy", ["raise", "stop"])
def test_hard_minimums_cannot_be_bypassed(policy):
    X, y, labels = _data()
    # No other category is allowed to share a group with A.
    with pytest.raises(ValueError):
        _model(min_group_size=9, max_difference=3, on_infeasible=policy).fit(X, y)
    # 26 events in total, but each category has an even event count.
    with pytest.raises(ValueError):
        _model(min_group_events=13, on_infeasible=policy).fit(X, labels)


def test_event_minimum_requires_binary_classification():
    X, y, _ = _data()
    with pytest.raises(ValueError, match="min_group_events|classification"):
        _model(min_group_events=1).fit(X, y)


@pytest.mark.parametrize(
    "field", ["min_group_size", "min_group_events", "min_group_fraction"]
)
@pytest.mark.parametrize("value", [True, 0, -1, 1.5, np.nan, np.inf])
def test_bad_support_values(field, value):
    with pytest.raises((TypeError, ValueError), match=field):
        JointGroups(2, **{field: value})


def test_event_floor_relearned_on_each_fold():
    from sklearn.model_selection import StratifiedKFold

    from structured_linear import cross_validate_models

    X, _, labels = _data()
    # Four events suffice on each training half, but not in A on its own.
    cv = list(StratifiedKFold(2, shuffle=True, random_state=17).split(X, labels))
    model = _model(min_group_events=4)
    result = cross_validate_models({"supported": model}, X, labels, cv=cv)
    for row, (train, _) in zip(result["folds"], cv):
        fitted = clone(model).fit(X[train], labels[train])
        assert row["maps"] == fitted.slope_maps_
        limits = fitted.slope_reports_[0]["support"]
        assert sum(limits["events"]) == int((labels[train] == "yes").sum())
        assert min(limits["events"]) >= 4
        assert sum(limits["counts"]) == len(train)


def test_search_limit_and_stopped_cut(monkeypatch):
    from structured_linear.groupers import _support

    X, y, _ = _data()
    monkeypatch.setattr(_support, "_MAX_STATES", 1)
    # No support search if the distance cutoff already meets the minimums.
    model = _model(min_group_size=8, max_difference=0, on_infeasible="stop")
    report = model.fit(X, y).slope_reports_[0]
    assert report["selected_group_count"] == 4
    assert report["support"]["counts"] == [8, 12, 16, 20]
    with pytest.raises(RuntimeError, match="search exceeded"):
        _model(min_group_size=9).fit(X, y)


def test_fraction_exact_decimal_boundary():
    X, y, _ = _data()
    index = np.arange(100) % len(X)
    assert 0.14 * len(index) > 14
    fit = _model(min_group_fraction=0.14).fit(X[index], y[index])
    assert fit.slope_reports_[0]["support"]["min_group_size"] == 14
