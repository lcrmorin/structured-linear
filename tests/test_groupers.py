import numpy as np
import pytest

from structured_linear import CategoryFusionRegressor
from structured_linear.groupers import group_categories, group_response_profiles
from structured_linear.models import CategoryFusionRegressor as NamespacedRegressor


def fixture():
    x = np.tile(np.repeat([-1.0, 0.0, 1.0], 20), 3)[:, None]
    category = np.repeat(["A", "B", "C"], 60)
    slope = np.repeat([1.0, -2.0, 1.0], 60)
    intercept = np.repeat([1.0, 1.0, 3.0], 60)
    return x, intercept + slope * x[:, 0], category


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("full", {"A": 0, "B": 1, "C": 2}),
        ("slopes", {"A": 0, "B": 1, "C": 0}),
        ("intercepts", {"A": 0, "B": 0, "C": 1}),
    ],
)
def test_gaussian_group_map(mode, expected):
    x, y, category = fixture()
    assert group_categories(x, y, category, mode=mode) == expected
    assert (
        group_categories(
            x,
            y,
            category,
            mode=mode,
            n_groups=len(set(expected.values())),
        )
        == expected
    )


def test_gaussian_reference_and_numeric_labels():
    x, y, _ = fixture()
    labels = np.repeat([0.1, 0.2, 0.3], 60)
    assert group_categories(
        x, y, labels, mode="intercepts", anchor=[1], n_groups=2
    ) == {
        0.1: 0,
        0.2: 1,
        0.3: 0,
    }


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("full", {"A": 0, "B": 0, "C": 1}),
        ("offset", {"A": 0, "B": 1, "C": 0}),
    ],
)
def test_regression_profile_group_map(mode, expected):
    x, y, category = fixture()
    y = y + 2 * (category == "C")
    assert group_response_profiles(x, y, category, mode=mode, n_groups=2) == expected


def test_binary_profiles_and_insufficient_overlap():
    x, _, category = fixture()
    outcomes = np.r_[np.tile(np.arange(20) < 4, 6), np.tile(np.arange(20) < 16, 3)]
    assert group_response_profiles(
        x, outcomes, category, kind="binary", n_groups=2
    ) == {
        "A": 0,
        "B": 0,
        "C": 1,
    }
    separated = x + np.repeat([0, 10, 20], 60)[:, None]
    with pytest.raises(ValueError, match="Overlap permits only 3 groups"):
        group_response_profiles(
            separated,
            outcomes,
            category,
            kind="binary",
            n_groups=2,
            max_cells=9,
            min_leaf_rows=20,
        )


def test_estimator_namespace_preserves_class_identity():
    assert NamespacedRegressor is CategoryFusionRegressor


def test_response_profile_task_inference_preserves_binary_label_equivalence():
    x, _, category = fixture()
    binary = np.r_[np.tile(np.arange(20) < 4, 6), np.tile(np.arange(20) < 16, 3)]
    y = np.where(binary, "yes", "no")
    for mode in ("full", "offset"):
        mapping, report = group_response_profiles(
            x, y, category, n_groups=2, mode=mode, return_report=True
        )
        expected, numeric_report = group_response_profiles(
            x,
            binary,
            category,
            n_groups=2,
            mode=mode,
            task="classification",
            return_report=True,
        )
        assert mapping == expected == {"A": 0, "B": 0, "C": 1}
        assert report["task"] == "classification"
        assert report["classes"] == ["no", "yes"]
        assert report["merges"] == numeric_report["merges"]


def test_response_profile_task_override_and_legacy_kind():
    x, _, category = fixture()
    target = np.where(category == "C", 1, 0)
    _, regression = group_response_profiles(
        x, target, category, n_groups=2, task="regression", return_report=True
    )
    assert regression["task"] == "regression"
    assert regression["classes"] is None
    assert regression["cost_metric"] == "cell_squared_error_increase"
    _, legacy = group_response_profiles(
        x, np.zeros(len(x)), category, n_groups=2, kind="binary", return_report=True
    )
    assert legacy["classes"] == [0, 1]
    with pytest.raises(ValueError, match="different tasks"):
        group_response_profiles(
            x, target, category, n_groups=2, task="regression", kind="binary"
        )
    with pytest.raises(ValueError, match="exactly two class labels"):
        group_response_profiles(
            x, category, category, n_groups=2, task="classification"
        )
