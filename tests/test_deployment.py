import json
from zipfile import ZipFile

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from structured_linear import deployment
from structured_linear.deployment import load_bundle, save_bundle
from structured_linear.groupers import GaussianCategoryGrouper, ResponseProfileGrouper
from structured_linear.persistence import load_grouping_report, save_grouping_report


@pytest.fixture
def training_data():
    pd = pytest.importorskip("pandas")
    x = np.tile(np.repeat([-1.0, 0.0, 1.0], 20), 3)
    labels = np.repeat(np.array([1, "1", "C"], dtype=object), 60)
    y = x + np.repeat([0.0, 0.0, 2.0], 60)
    return pd.DataFrame({"value": x, "segment": labels}), y


def make_scoring_pipeline(grouper, model):
    return make_pipeline(
        grouper,
        ColumnTransformer(
            [("group", OneHotEncoder(handle_unknown="ignore"), [1])],
            remainder="passthrough",
        ),
        model,
    )


@pytest.mark.parametrize("kind", ["gaussian", "profile"])
def test_bundle_reloads_complete_grouping_pipeline(training_data, kind, tmp_path):
    X, y = training_data
    options = dict(
        category_feature="segment", handle_unknown="use_encoded_value", unknown_value=-7
    )
    if kind == "gaussian":
        pipeline = make_scoring_pipeline(
            GaussianCategoryGrouper(**options), Ridge()
        ).fit(X, y)
    else:
        grouper = ResponseProfileGrouper(n_groups=2, kind="binary", **options)
        pipeline = make_scoring_pipeline(grouper, LogisticRegression()).fit(X, y > 0)

    path = tmp_path / "scoring.zip"
    save_bundle(pipeline, path, source_commit="fixture-revision")
    bundle = load_bundle(path)
    evaluation = X.iloc[[0, 60, 120]].copy()
    evaluation.loc[evaluation.index[-1], "segment"] = "new"
    np.testing.assert_array_equal(
        bundle.predict(evaluation), pipeline.predict(evaluation)
    )
    if kind == "profile":
        np.testing.assert_allclose(
            bundle.predict_proba(evaluation), pipeline.predict_proba(evaluation)
        )

    assert bundle.schema == {
        "feature_names": ["value", "segment"],
        "feature_count": 2,
        "category_column": 1,
        "numeric_columns": [0],
        "handle_unknown": "use_encoded_value",
        "unknown_value": -7,
    }
    assert bundle.metadata["source_commit"] == "fixture-revision"
    assert bundle.metadata["versions"]["scikit-learn"]
    assert bundle.category_map == pipeline[0].category_map_
    assert bundle.grouping_report == pipeline[0].grouping_report_
    assert bundle.model[0].category_map_ == bundle.category_map
    assert bundle.model[0].transform(evaluation)[-1, 1] == -7

    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["version"] == 1
        report_path = tmp_path / "report.json"
        report_path.write_bytes(archive.read("grouping-report.json"))
    assert load_grouping_report(report_path) == bundle.grouping_report


def test_bundle_rejects_schema_mismatch_and_unseen_category(training_data, tmp_path):
    X, y = training_data
    pipeline = make_scoring_pipeline(
        GaussianCategoryGrouper(category_feature="segment"),
        Ridge(),
    ).fit(X, y)
    path = tmp_path / "model.zip"
    save_bundle(pipeline, path)
    bundle = load_bundle(path)

    with pytest.raises(ValueError, match="columns in this order"):
        bundle.predict(X[["segment", "value"]])
    with pytest.raises(ValueError, match="columns in this order"):
        bundle.predict(X[["segment"]])
    with pytest.raises(ValueError, match="numeric values in column 'value'"):
        bundle.predict(X.assign(value=X["value"].astype(str)))
    with pytest.raises(ValueError, match="Unknown category 'new'"):
        bundle.predict(X.assign(segment="new"))


def test_version_mismatch_is_checked_before_model_load(
    training_data, tmp_path, monkeypatch
):
    X, y = training_data
    pipeline = make_scoring_pipeline(GaussianCategoryGrouper(), Ridge()).fit(X, y)
    path = tmp_path / "bundle.zip"
    save_bundle(pipeline, path)
    versions = deployment._versions()
    monkeypatch.setattr(deployment, "_versions", lambda: dict(versions, numpy="other"))
    restored = load_bundle(path, strict_versions=False)
    np.testing.assert_allclose(restored.predict(X), pipeline.predict(X))

    def unexpected_load(*args, **kwargs):
        pytest.fail("The model was deserialized before compatibility was checked.")

    monkeypatch.setattr(deployment.joblib, "load", unexpected_load)
    with pytest.raises(ValueError, match="Bundle version mismatch: numpy"):
        load_bundle(path)


def test_standalone_grouping_report_preserves_typed_keys(training_data, tmp_path):
    X, y = training_data
    grouper = GaussianCategoryGrouper().fit(X, y)
    path = tmp_path / "grouping.json"
    save_grouping_report(grouper.grouping_report_, path)
    report = load_grouping_report(path)
    assert report == grouper.grouping_report_
    assert list(map(type, report["category_counts"])) == [int, str, str]
    assert set(report["bic_by_group_count"]) == {1, 2, 3}
