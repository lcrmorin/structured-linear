import numpy as np
import pytest
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    clone,
    is_classifier,
    is_regressor,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from structured_linear import (
    GaussianCategoryGrouper,
    GroupedModel,
    ResponseProfileGrouper,
)
from structured_linear.persistence import load_model, save_model


def regression_data():
    x = np.tile(np.arange(6.0), 3)
    labels = np.repeat(["A", "B", "C"], 6)
    y = np.where(labels == "B", 2 - 3 * x, x + 1)
    return np.column_stack((x, labels)), y, labels


def test_regression_independent_fits_and_reporting(tmp_path):
    X, y, labels = regression_data()
    estimator = LinearRegression()
    grouper = GaussianCategoryGrouper(n_groups=2)
    model = GroupedModel(estimator, group_feature=0, grouper=grouper)
    assert is_regressor(model)
    with pytest.raises(NotFittedError):
        model.predict(X)
    X = X[:, ::-1]
    model.fit(X, y)
    assert model.category_map_ == {"A": 0, "C": 0, "B": 1}
    assert model.grouper_ is not grouper
    assert not hasattr(grouper, "category_map_")
    assert model.models_[0] is not model.models_[1]
    assert not hasattr(estimator, "coef_")
    assert not hasattr(model, "predict_proba")
    np.testing.assert_array_equal(model.predict_groups(X), (labels == "B").astype(int))
    np.testing.assert_allclose(model.predict(X), y)
    assert model.score(X, y) == pytest.approx(1.0)
    effects = model.effect_table()
    assert [r["feature"] for r in effects] == [None, 1, None, 1]
    np.testing.assert_allclose([r["coefficient"] for r in effects], [1, 1, 2, -3])
    for row in model.performance_table(X, y):
        assert row["rmse"] < 1e-10
        assert row["mae"] < 1e-10
    table = model.group_table()
    assert table[0]["categories"] == ["A", "C"]
    table[0]["categories"].clear()
    assert model.group_report_[0]["categories"] == ["A", "C"]
    path = tmp_path / "grouped.joblib"
    save_model(model, path)
    np.testing.assert_allclose(load_model(path).predict(X), y)


def test_under_supported_and_unseen_use_pooled_predictions_in_input_order():
    X = [[0, "rare"], [1, "ok"], [2, "ok"], [3, "ok"], [4, "ok"], [6, "positive"]]
    y = np.array(["no", "yes", "yes", "no", "no", "yes"])
    model = GroupedModel(LogisticRegression(), min_events=2)
    assert is_classifier(model)
    assert not model.__sklearn_tags__().classifier_tags.multi_class
    model.fit(X, y)
    assert set(model.models_) == {"ok"}
    assert model.group_report_[0]["reason"] == "min_events"
    assert model.group_report_[1]["non_events"] == 2
    assert model.group_report_[1]["events"] == 2
    query = [[0, "new"], [2, "ok"], [3, "rare"], [1, "ok"]]
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    np.testing.assert_array_equal(model.predict_groups(query), [None, "ok", None, "ok"])
    expected = LogisticRegression().fit(np.arange(7)[[0, 1, 2, 3, 4, 6], None], y)
    np.testing.assert_allclose(
        model.predict_proba(query)[[0, 2]], expected.predict_proba([[0], [3]])
    )
    np.testing.assert_allclose(
        model.predict_proba(query)[[1, 3]],
        model.models_["ok"].predict_proba([[2], [1]]),
    )
    actual = ["no", "no", "yes", "yes"]
    table = model.performance_table(query, actual)
    assert [row["group"] for row in table] == [None, "ok", "rare"]
    assert table[0]["auc"] is None
    assert table[0]["fallback"]
    assert 0 <= table[1]["auc"] <= 1
    assert table[1]["observed"] == 0.5
    assert table[1]["log_loss"] > 0
    assert model.score(query, actual) == np.mean(model.predict(query) == actual)
    assert model.effect_table()[0]["fallback"]
    with pytest.raises(ValueError, match="labels"):
        model.performance_table(query, ["a", "yes", "yes", "yes"])


def test_names_and_strict_support_policy():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"sector": ["A", "A", "B", "B", "B"], "x": [1, 2, 3, 4, 5]})
    y = [0, 1, 0, 1, 0]
    model = GroupedModel(
        LogisticRegression(), group_feature="sector", min_non_events=2, fallback="error"
    )
    with pytest.raises(ValueError, match="min_non_events"):
        model.fit(X, y)
    model.set_params(min_non_events=1).fit(X, y)
    assert model.pooled_model_ is None
    assert model.effect_table()[1]["feature"] == "x"
    with pytest.raises(ValueError, match="Unknown category"):
        model.predict(X.assign(sector="new"))
    with pytest.raises(ValueError, match="same order"):
        model.predict(X[["x", "sector"]])
    with pytest.raises(ValueError):
        model.fit(X.assign(sector="A"), [0] * len(X))
    assert set(model.models_) == {"A", "B"}


def test_group_membership_learned_inside_training_fold():
    X, y, labels = regression_data()
    pipeline = make_pipeline(
        GroupedModel(
            Ridge(),
            grouper=GaussianCategoryGrouper(n_groups=1),
        )
    )
    cv = GroupKFold(3)
    result = cross_validate(
        pipeline, X, y, groups=labels, cv=cv, return_estimator=True, error_score="raise"
    )
    for (train, test), fitted in zip(cv.split(X, y, labels), result["estimator"]):
        model = fitted[-1]
        assert set(model.category_map_) == set(labels[train])
        np.testing.assert_array_equal(model.predict_groups(X[test]), None)
        np.testing.assert_allclose(
            fitted.predict(X[test]),
            model.pooled_model_.predict(X[test, :1].astype(float)),
        )
    assert not hasattr(pipeline[-1], "category_map_")


def test_support_is_checked_on_merged_groups_and_no_proba_models_work():
    X = np.column_stack((np.tile([-1, 1], 40), np.repeat(["A", "B"], 40)))
    y = np.repeat(["no", "yes"], 40)
    model = GroupedModel(
        LinearSVC(),
        min_events=20,
        min_non_events=20,
        grouper=ResponseProfileGrouper(
            n_groups=1,
            min_leaf_rows=10,
            keep_original=True,
        ),
    ).fit(X, y)
    assert len(model.models_) == 1
    assert not hasattr(model, "predict_proba")
    assert model.performance_table(X, y)[0]["events"] == 40
    model = GroupedModel(DummyClassifier()).fit(X, y)
    assert model.models_ == {}
    assert model.group_report_[1]["reason"] == "min_non_events"
    assert model.predict(X).shape == y.shape
    with pytest.raises(TypeError, match="linear"):
        model.effect_table()


class ReverseClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)[::-1]
        return self

    def predict_proba(self, X):
        return np.tile([0.75, 0.25], (len(X), 1))

    def predict(self, X):
        return np.repeat(self.classes_[0], len(X))


def test_reversed_class_order_after_refit():
    X = [[0, "a"], [1, "a"], [2, "b"], [3, "b"]]
    y = [0, 1, 0, 1]
    model = GroupedModel(ReverseClassifier()).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), np.tile([0.25, 0.75], (4, 1)))
    np.testing.assert_array_equal(model.predict(X), 1)
    model.set_params(estimator=DummyRegressor(), min_samples=3).fit(X, y)
    assert model.group_report_[0]["reason"] == "min_samples"
    assert not hasattr(model, "classes_")
    assert is_regressor(model)
    assert not hasattr(model, "predict_proba")


@pytest.mark.parametrize(
    "param,value",
    [
        ("group_feature", "missing"),
        ("group_feature", True),
        ("group_feature", 2),
        ("fallback", "global"),
        ("min_samples", 0),
        ("min_events", 1.1),
        ("min_non_events", False),
    ],
)
def test_invalid_parameters(param, value):
    model = GroupedModel(Ridge()).set_params(**{param: value})
    with pytest.raises(ValueError, match=param):
        clone(model).fit([[1, 1], [1, 2]], [1, 2])


def test_invalid_inputs():
    model = GroupedModel(Ridge())
    with pytest.raises(ValueError, match="finite"):
        model.fit([[float("inf"), "a"], [0, "b"]], [1, 2])
    with pytest.raises(ValueError):
        model.fit([[0, np.nan], [1, "b"]], [1, 2])
    with pytest.raises(ValueError, match="binary"):
        GroupedModel(LogisticRegression()).fit([[1, 1], [2, 2], [3, 3]], [1, 2, 3])


def test_automatic_grouper_task_follows_explicit_outer_regression():
    X = np.column_stack((np.tile([-1, 1], 40), np.repeat(["A", "B"], 40)))
    y = np.tile([0, 1], 40)
    grouper = ResponseProfileGrouper(n_groups=1, min_leaf_rows=10)
    model = GroupedModel(Ridge(), grouper=grouper).fit(X, y)
    assert model.grouper_.task_ == "regression"
    assert grouper.task == "auto"
    model.set_params(grouper__task="classification").fit(X, y)
    assert model.grouper_.task_ == "classification"
    assert model.task_ == "regression"
