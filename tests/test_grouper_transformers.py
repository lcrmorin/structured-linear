import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline

from structured_linear.groupers import GaussianCategoryGrouper, ResponseProfileGrouper


def fixture():
    x = np.tile(np.repeat([-1.0, 0.0, 1.0], 20), 3)
    labels = np.repeat(["A", "B", "C"], 60)
    y = x + np.repeat([0, 1, 2], 60)
    return np.column_stack((x, labels)), y, labels


@pytest.fixture(
    params=[
        GaussianCategoryGrouper(n_groups=1),
        ResponseProfileGrouper(n_groups=1, min_leaf_rows=20),
    ]
)
def grouper(request):
    return clone(request.param)


def test_pipeline_learns_category_map_inside_each_training_fold(grouper):
    X, y, labels = fixture()
    cv = GroupKFold(n_splits=3)
    pipeline = make_pipeline(
        grouper.set_params(handle_unknown="use_encoded_value", unknown_value=-9),
        LinearRegression(),
    )
    result = cross_validate(
        pipeline, X, y, groups=labels, cv=cv, return_estimator=True, error_score="raise"
    )
    for (train, test), fitted in zip(cv.split(X, y, labels), result["estimator"]):
        transformer = fitted[0]
        assert transformer.category_map_ == dict.fromkeys(labels[train], 0)
        np.testing.assert_array_equal(transformer.transform(X[test])[:, -1], -9)
        assert np.isfinite(fitted.predict(X[test])).all()
    assert not hasattr(grouper, "category_map_")


def test_unseen_category_raises_by_default(grouper):
    X, y, _ = fixture()
    with pytest.raises(NotFittedError):
        grouper.transform(X)
    grouper.fit(X, y)
    with pytest.raises(ValueError, match="Unknown category 'new'"):
        grouper.transform([[0, "new"]])


def test_dataframe_column_and_preserving_original_category(grouper):
    pd = pytest.importorskip("pandas")
    X, y, labels = fixture()
    frame = pd.DataFrame({"segment": labels, "x": X[:, 0].astype(float)})
    grouper.set_params(category_feature="segment", keep_original=True)
    transformed = grouper.set_output(transform="pandas").fit_transform(frame, y)
    assert list(transformed.columns) == ["segment", "x", "segment_group"]
    np.testing.assert_array_equal(transformed["segment"], labels)
    np.testing.assert_array_equal(transformed["segment_group"], 0)
    with pytest.raises(ValueError, match="same order"):
        grouper.transform(frame[["x", "segment"]])


def test_gaussian_report_distinguishes_selected_merges_from_bic_search():
    x = np.tile([-1.0, 0.0, 1.0], 24)
    labels = np.repeat(["A", "B", "C"], 24)
    y = np.where(labels == "B", 1 - 2 * x, np.where(labels == "A", 1 + x, 3 + x))
    X = np.column_stack((x, labels))
    fitted = GaussianCategoryGrouper(mode="slopes").fit(X, y)

    report = fitted.grouping_report_
    assert report["category_counts"] == {"A": 24, "B": 24, "C": 24}
    assert report["groups"] == [["A", "C"], ["B"]]
    assert report["selected_group_count"] == 2
    assert report["selection"] == "bic"
    assert min(report["bic_by_group_count"], key=report["bic_by_group_count"].get) == 2
    assert report["overlap"] is None
    assert report["merges"][0]["left"] == ["A"]
    assert report["merges"][0]["right"] == ["C"]
    assert [step["in_selected_partition"] for step in report["merges"]] == [True, False]
    assert [step["cost"] for step in report["merges"]] == pytest.approx([0, 96])


def test_profile_report_records_merge_and_final_overlap_block():
    x = np.r_[
        np.tile([-1.0, 1.0], 20), np.tile([-1.0, 1.0], 20), np.tile([9.0, 11.0], 20)
    ]
    labels = np.repeat(["A", "B", "C"], 40)
    y = np.repeat([0.0, 1.0, 2.0], 40)
    X = np.column_stack((x, labels))
    grouper = ResponseProfileGrouper(
        n_groups=1, on_overlap="keep", max_cells=4, min_leaf_rows=20
    ).fit(X, y)

    report = grouper.grouping_report_
    assert report["category_counts"] == {"A": 40, "B": 40, "C": 40}
    assert report["groups"] == [["A", "B"], ["C"]]
    assert report["requested_group_count"] == 1
    assert report["selected_group_count"] == 2
    assert report["stop_reason"] == "insufficient_overlap"
    assert report["merges"] == [
        dict(
            left=["A"],
            right=["B"],
            cost=20.0,
            group_count_after=2,
            in_selected_partition=True,
        )
    ]
    assert report["overlap"] == dict(
        cell_count=4,
        min_cell_count=5,
        min_shared_cells=2,
        blocked_pairs=[dict(left=["A", "B"], right=["C"], shared_cells=0)],
    )
    np.testing.assert_array_equal(grouper.transform(X)[:, -1], labels == "C")
    with pytest.raises(ValueError, match="Overlap permits only 2 groups"):
        clone(grouper).set_params(on_overlap="error").fit(X, y)


def test_refit_replaces_profile_report(grouper):
    X, y, labels = fixture()
    grouper.fit(X, y)
    grouper.fit(X[labels != "C"], y[labels != "C"])
    assert grouper.grouping_report_["category_counts"] == {"A": 60, "B": 60}


def test_profile_transformer_learns_string_labels_and_resets_task_on_refit():
    from sklearn.linear_model import LogisticRegression

    X, y, labels = fixture()
    binary = np.where(labels == "C", "yes", "no")
    pipeline = make_pipeline(
        ResponseProfileGrouper(n_groups=2), LogisticRegression()
    ).fit(X, binary)
    grouper = pipeline[0]
    assert grouper.task_ == "classification"
    np.testing.assert_array_equal(grouper.classes_, ["no", "yes"])
    assert pipeline.predict(X).shape == binary.shape
    assert grouper.fit(X, y).task_ == "regression"
    assert not hasattr(grouper, "classes_")


def test_legacy_profile_transformer_with_no_task_attribute():
    X, _, labels = fixture()
    grouper = ResponseProfileGrouper(n_groups=2, kind="binary")
    del grouper.task
    assert clone(grouper).fit(X, labels == "C").task_ == "classification"


def test_report_tables_match_the_fitted_map_and_are_independent(grouper):
    X, y, labels = fixture()
    with pytest.raises(NotFittedError):
        grouper.category_table()
    with pytest.raises(NotFittedError):
        grouper.merge_table()

    grouper.fit(X, y)
    assert grouper.category_table() == [
        dict(category=label, group=grouper.category_map_[label], count=60)
        for label in np.unique(labels)
    ]
    rows = grouper.merge_table()
    report = grouper.grouping_report_
    assert rows == [
        dict(step=index, **merge)
        for index, merge in enumerate(report["merges"], start=1)
    ]
    rows[0]["left"].clear()
    assert report["merges"][0]["left"]
