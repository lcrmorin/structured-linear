from copy import deepcopy

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from structured_linear import GaussianCategoryGrouper, ResponseProfileGrouper


def profile(**kwargs):
    return ResponseProfileGrouper(
        n_groups=1, max_cells=1, min_cell_count=1, min_shared_cells=1, **kwargs
    )


def test_stability_uses_category_pairs_not_arbitrary_group_ids():
    x = np.tile(np.arange(20), 3)
    labels = np.repeat(["B", "A", "C"], 20)
    X = np.column_stack((x, labels))
    y = (labels == "A") * 7.0 + np.where(labels == "C", -x, x)
    fitted = GaussianCategoryGrouper(mode="slopes", n_groups=2).fit(X, y)
    mapping, report = deepcopy(fitted.category_map_), deepcopy(fitted.grouping_report_)
    result = fitted.stability_report(X, y, random_state=4, n_resamples=10)

    assert result["categories"] == ["B", "A", "C"]
    assert result["n_successful"] == 10
    np.testing.assert_array_equal(result["joint_counts"], np.full((3, 3), 10))
    np.testing.assert_array_equal(
        result["co_membership"], [[1, 1, 0], [1, 1, 0], [0, 0, 1]]
    )
    for draw in result["resamples"]:
        assert draw["error"] is None
        assert draw["selected_group_count"] == 2
        assert draw["adjusted_rand_score"] == 1
        assert draw["stop_reason"] == "requested_group_count"
    assert fitted.category_map_ == mapping
    assert fitted.grouping_report_ == report


def test_stability_excludes_missing_categories_from_pair_denominators():
    X = [[0, "A"], [1, "B"]]
    y = [0, 1]
    fitted = profile(task="regression").fit(X, y)
    report = fitted.stability_report(X, y, n_resamples=20, random_state=0)
    draws = np.random.RandomState(0).randint(2, size=(20, 2))
    present = np.column_stack([(draws == i).any(axis=1) for i in [0, 1]]).astype(int)
    joint = present.T @ present
    assert 0 < joint[0, 1] < report["n_successful"] == 20
    np.testing.assert_array_equal(report["joint_counts"], joint)
    np.testing.assert_array_equal(report["co_membership_counts"], joint)
    np.testing.assert_array_equal(report["co_membership"], np.ones((2, 2)))
    assert any(draw["adjusted_rand_score"] is None for draw in report["resamples"])


@pytest.mark.parametrize("labels", [[0, 1], ["no", "yes"]])
def test_one_class_draws_are_failures_not_regression_or_negative_evidence(labels):
    X = [[0, "A"], [1, "B"]]
    fitted = profile().fit(X, labels)
    assert fitted.task_ == "classification"
    # This first draw contains only the second row.
    result = fitted.stability_report(X, labels, n_resamples=1, random_state=1)
    assert result["n_failed"] == result["n_resamples"] == 1
    assert result["n_successful"] == 0
    assert "two class labels" in result["resamples"][0]["error"]
    assert np.isnan(result["co_membership"]).all()
    assert not result["joint_counts"].any()


def test_entity_resampling_includes_all_rows_and_preserves_dataframe_column():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"sector": ["A", "B", "A", "A"], "x": [1, 2, 3, 4]})
    y = ["no", "yes", "yes", "no"]
    fitted = profile(category_feature="sector").fit(X, y)
    kwargs = dict(n_resamples=12, random_state=7, groups=[1, 1, 2, 2])
    report = fitted.stability_report(X, y, **kwargs)
    # Both entities have both classes. Only the first has category B.
    n_b = (np.random.RandomState(7).randint(2, size=(12, 2)) == 0).any(axis=1).sum()
    assert report["n_successful"] == 12
    np.testing.assert_array_equal(report["joint_counts"], [[12, n_b], [n_b, n_b]])
    np.testing.assert_equal(report, fitted.stability_report(X, y, **kwargs))
    assert fitted.category_feature == "sector"
    assert fitted.feature_names_in_.tolist() == ["sector", "x"]


def test_stability_reports_identifiability_failures():
    X = [[-1, "A"], [1, "A"]]
    fitted = GaussianCategoryGrouper(n_groups=1).fit(X, [1, 2])
    report = fitted.stability_report(X, [1, 2], n_resamples=20, random_state=0)
    assert 0 < report["n_failed"] < 20
    assert report["joint_counts"][0, 0] == 20 - report["n_failed"]
    assert any("not identifiable" in (r["error"] or "") for r in report["resamples"])


def test_stability_validates_fitted_state_and_training_inputs():
    X = [[0, "A"], [1, "B"]]
    y = ["no", "yes"]
    grouper = profile()
    with pytest.raises(NotFittedError):
        grouper.stability_report(X, y)
    grouper.fit(X, y)
    for count in (0, True, 2.5):
        with pytest.raises(ValueError, match="n_resamples"):
            grouper.stability_report(X, y, n_resamples=count)
    with pytest.raises(ValueError, match="category counts"):
        grouper.stability_report([[1, "A"], [0, "A"]], y)
    for groups in ([1], [1, None], [1, np.nan]):
        with pytest.raises(ValueError, match="groups"):
            grouper.stability_report(X, y, groups=groups)
