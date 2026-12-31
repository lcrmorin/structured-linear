"""Regression tests for reusable maps, fit state, and portable scoring."""

import json
import sqlite3

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from structured_linear import (
    CategoryFusion,
    ConditionalEffectGrouper,
    DataSharedLasso,
    FusedScorecard,
    GaussianCategoryGrouper,
    GroupedModel,
    Pliable,
    ResponseProfileGrouper,
)
from structured_linear.export import to_dict, to_sql
from structured_linear.groupers import FixedGrouper
from structured_linear.persistence import load_maps, save_maps


@pytest.mark.parametrize(
    "template",
    [
        GaussianCategoryGrouper(n_groups=2),
        ConditionalEffectGrouper(n_groups=2),
        ResponseProfileGrouper(n_groups=2),
    ],
)
def test_failed_refit_preserves_previous_grouper_and_schema(template):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"x": np.arange(60), "category": np.tile(["A", "B"], 30)})
    y = X["x"].to_numpy() ** 2
    grouper = clone(template).fit(X, y)
    expected = grouper.transform(X)
    previous = grouper.category_map_
    with pytest.raises(ValueError, match="n_groups"):
        grouper.fit(pd.DataFrame({"x": y, "other": y, "category": "A"}), y)
    assert grouper.category_map_ is previous
    assert grouper.category_feature_ == 1
    assert grouper.n_features_in_ == 2
    np.testing.assert_array_equal(grouper.feature_names_in_, X.columns)
    np.testing.assert_array_equal(grouper.transform(X), expected)
    grouper.fit(X.to_numpy(), y)
    assert not hasattr(grouper, "feature_names_in_")


def test_fixed_map_preserves_unobserved_assignments_without_y():
    d = {1: 9, "1": 10, "A": 9}
    grouper = FixedGrouper(d).fit([[1]])
    d[1] = 2
    assert grouper.category_map_ == {1: 9, "1": 10, "A": 9}
    assert grouper.grouping_report_["category_counts"] == {1: 1, "1": 0, "A": 0}
    assert grouper.merge_table() == []
    assert not hasattr(grouper, "stability_report")
    np.testing.assert_array_equal(
        grouper.transform([[1], ["1"], ["A"]]), [[9], [10], [9]]
    )
    with pytest.raises(ValueError, match="Unknown category"):
        grouper.transform([["new"]])


def test_fixed_map_handles_unknowns_and_names():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"section": ["A", "B"], "x": [2, 4]})
    template = FixedGrouper(
        {"A": 2},
        category_feature="section",
        keep_original=True,
        handle_unknown="use_encoded_value",
        unknown_value=-8,
    )
    fitted = clone(template).set_output(transform="pandas")
    got = fitted.fit_transform(frame, ["no", "yes"])
    assert got["section_group"].tolist() == [2, -8]
    assert got["section"].tolist() == ["A", "B"]
    assert fitted.grouping_report_["unknown_count"] == 1
    assert not hasattr(template, "category_map_")


@pytest.mark.parametrize(
    "mapping", [{}, {"A": -1}, {"A": 1.5}, {"A": True}, {np.nan: 1}]
)
def test_bad_fixed_maps_fail(mapping):
    with pytest.raises(ValueError):
        FixedGrouper(mapping).fit([["A"]])


def test_models_project_fixed_maps_to_supported_groups():
    grouper = FixedGrouper({"A": 9, "B": 4, "C": 9, "D": 2, "E": 4})
    X = [[x, c] for c in "ABC" for x in range(5)]
    y = [float(x) if c == "B" else 2.0 * x for x, c in X]
    local = GroupedModel(LinearRegression(), grouper=grouper).fit(X, y)
    joint = Pliable(
        grouper=grouper, task="regression", handle_unknown="shared", alpha=0.1
    ).fit(X, y)
    for model in (joint, local):
        assert model.category_map_ == {"A": 1, "B": 0, "C": 1}
        assert model.grouper_.grouping_report_["source_group_ids"] == [4, 9]
        assert np.isfinite(model.predict([[2, "D"], [2, "E"]])).all()
        with pytest.raises(ValueError, match="Unknown category"):
            model.fit([*X, [2, "new"]], [*y, 3])
    assert not hasattr(grouper, "category_map_")
    assert local.predict_groups([[2, "D"], [2, "E"]]).tolist() == [None, None]


def test_maps_and_reports_roundtrip_with_typed_keys(tmp_path):
    path = tmp_path / "maps.json"
    X = [[x, x**2, c] for c in ("A", "B", "C") for x in (0.0, 0.5, 1.0)]
    y = [x if c == "A" else -x for x, _, c in X]
    model = Pliable(category_feature=2, slope_groups={0: 2}, alpha=0.02).fit(X, y)
    maps = dict(model.slope_maps_, **{"0": {1: 3, "1": 5}})
    save_maps(maps, path, reports=model.slope_reports_)
    assert load_maps(path) == maps
    result, reports = load_maps(path, return_reports=True)
    assert list(result) == [0, 1, "0"]
    assert reports == model.slope_reports_
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Report categories"):
        save_maps(maps, path, reports={"0": reports[0]})
    assert path.read_bytes() == original
    data = json.loads(original)
    data["entries"].append(data["entries"][0])
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Duplicate predictor"):
        load_maps(path)
    save_maps(maps, path)
    assert load_maps(path, return_reports=True) == (maps, {})


@pytest.mark.parametrize("policy", ["shared", "error", None])
def test_maps_optional_policy_and_feature_order(tmp_path, policy):
    path = tmp_path / "maps.json"
    maps = {"z": {"A": 0}, 1: {"A": 3}, "1": {"A": 5}}
    save_maps(maps, path, handle_unknown=policy)
    if policy is None:
        assert "handle_unknown" not in json.loads(path.read_text())
    metadata = {"feature_order": ["z", 1, "1"], "handle_unknown": policy}
    assert load_maps(path) == maps
    assert load_maps(path, return_reports=True) == (maps, {})
    assert load_maps(path, return_metadata=True) == (maps, metadata)
    result = load_maps(path, return_metadata=True, return_reports=True)
    assert result == (maps, {}, metadata)


def test_invalid_map_policy_rejected_on_write_and_read(tmp_path):
    path = tmp_path / "maps.json"
    maps = {"x": {"A": 0}}
    save_maps(maps, path, handle_unknown="error")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="handle_unknown"):
        save_maps(maps, path, handle_unknown="pooled")
    assert path.read_bytes() == original
    data = json.loads(original)
    data["handle_unknown"] = "unknown"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="handle_unknown"):
        load_maps(path)


def test_mixed_segment_types_rejected_at_sql_conversion():
    X = [[x, c] for c in (1, "1") for x in range(4)]
    y = [x if c == 1 else 5 * x for x, c in X]
    model = Pliable(task="regression", category_feature=1, alpha=0.0).fit(X, y)
    spec = to_dict(model)
    with pytest.raises(ValueError, match="mixed text and numeric"):
        to_sql(spec, ["x", "section"])


@pytest.mark.parametrize("label,sql_type", [("1", "INTEGER"), (1, "TEXT")])
def test_sql_unknown_labels_do_not_match_by_affinity(label, sql_type):
    X = [[x, label] for x in range(4)]
    model = Pliable(task="regression", category_feature=1).fit(X, [1, 2, 3, 4])
    sql = to_sql(to_dict(model), ["x", "section"])
    with sqlite3.connect(":memory:") as db:
        db.execute(f"CREATE TABLE inputs(x REAL, section {sql_type})")
        db.execute("INSERT INTO inputs VALUES(1,?)", (label,))
        assert db.execute(f"SELECT {sql} FROM inputs").fetchone()[0] is None


@pytest.mark.parametrize(
    "family", [Pliable, FusedScorecard, DataSharedLasso, CategoryFusion]
)
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_array_api_json_and_sql_parity(family, task):
    xp = pytest.importorskip("array_api_strict")
    rows = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] * 4
    y = (
        [0, 1, 1, 0] * 3 + [0, 1, 0, 1]
        if task == "classification"
        else [0.0, 1.0, 3.0, 5.0] * 4
    )
    options = {"modifier_features": [1]} if family == Pliable else {}
    X = xp.asarray(rows, dtype=xp.float64)
    model = family(task=task, alpha=0.01, **options).fit(X, xp.asarray(y))
    spec = json.loads(json.dumps(to_dict(model), allow_nan=False))
    score = to_sql(spec, ["x", "c"])
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE inputs(x REAL, c REAL)")
        db.executemany("INSERT INTO inputs VALUES (?,?)", rows)
        output = [row[0] for row in db.execute(f"SELECT {score} FROM inputs")]
    expected = getattr(model, "decision_function", model.predict)(X)
    np.testing.assert_allclose(output, np.asarray(expected), atol=1e-10)
