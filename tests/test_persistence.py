import joblib
import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from structured_linear import CategoryFusionClassifier, CategoryFusionRegressor
from structured_linear.persistence import (
    load_mapping,
    load_model,
    save_mapping,
    save_model,
)


@pytest.mark.parametrize(
    "model", [CategoryFusionRegressor(), CategoryFusionClassifier()]
)
def test_category_pipeline_persistence(model, tmp_path):
    X = [[0, "a"], [1, "a"], [2, "a"], [3, "a"], [0, "b"], [1, "b"], [2, "b"], [3, "b"]]
    y = [0, 0, 1, 0, 1, 1, 0, 1]
    pipeline = Pipeline([("transform", FunctionTransformer()), ("model", model)]).fit(
        X, y
    )
    filename = tmp_path / "model.joblib"
    save_model(pipeline, filename)
    restored = load_model(filename)
    method = "predict_proba" if hasattr(model, "predict_proba") else "predict"
    assert_allclose(getattr(restored, method)(X), getattr(pipeline, method)(X))
    np.testing.assert_array_equal(
        restored[-1].cluster_labels_, pipeline[-1].cluster_labels_
    )


def test_mapping_json_round_trip_preserves_label_types(tmp_path):
    path = tmp_path / "groups.json"
    original = {np.int64(1): np.int64(0), "1": 1, np.float64(1.5): "risk", "café": 2}
    save_mapping(original, path)
    result = load_mapping(path)
    assert result == original
    assert list(map(type, result)) == [int, str, float, str]
    assert "café" in path.read_text(encoding="utf-8")


def test_mapping_rejects_duplicate_labels_in_file(tmp_path):
    path = tmp_path / "groups.json"
    path.write_text(
        '{"format":"structured-linear-category-map","version":1,"pairs":[[1,0],[1,1]]}'
    )
    with pytest.raises(ValueError, match="Duplicate category"):
        load_mapping(path)


def test_failed_model_save_keeps_existing_artifact(tmp_path, monkeypatch):
    from sklearn.linear_model import LinearRegression

    path = tmp_path / "model.joblib"
    model = LinearRegression().fit([[0], [1]], [0, 1])
    save_model(model, path)
    original = path.read_bytes()

    def fail_dump(model, stream):
        stream.write(b"incomplete")
        raise OSError("write failed")

    monkeypatch.setattr(joblib, "dump", fail_dump)
    with pytest.raises(OSError, match="write failed"):
        save_model(model, path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
