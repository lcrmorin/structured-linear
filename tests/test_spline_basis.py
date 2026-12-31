"""Mechanical checks for the one-column spline transformation."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import SplineTransformer

from structured_linear import Spline


@pytest.mark.parametrize("scale", [None, 100_000])
def test_training_recipe_and_original_unit_grid(scale):
    raw = np.array([-800_000, -100, 0, 0, 1, 200, 1_000, 850_000, 2e8, np.nan])
    spline = Spline(asinh_scale=scale).fit(raw[:, None])
    values = raw[:-1] if scale is None else np.arcsinh(raw[:-1] / scale)
    low, high = np.quantile(values, [0.01, 0.99])
    trained = values.clip(low, high)
    median = np.median(trained)
    knots = np.quantile(trained, [0, 0.25, 0.5, 0.75, 1])
    basis = SplineTransformer(degree=3, knots=knots[:, None], include_bias=False)
    z = basis.fit_transform(trained[:, None])
    expected = (z - basis.transform([[median]])) / np.maximum(z.std(axis=0), 0.05)
    np.testing.assert_allclose(spline.knots_, knots)
    np.testing.assert_allclose(spline.transform(raw[:-1, None])[:, :-1], expected)
    anchors = np.array([low, median, high])
    if scale is not None:
        anchors = np.sinh(anchors) * scale
    np.testing.assert_allclose(
        [spline.lower_, spline.reference_, spline.upper_], anchors
    )
    assert np.all(np.diff(spline.grid_) > 0)
    assert spline.reference_ in spline.grid_
    np.testing.assert_allclose(spline.grid_[[0, -1]], anchors[[0, -1]])
    assert spline.n_features_out_ == 7


def test_missing_indicator_and_fixed_training_limits():
    spline = Spline(asinh_scale=2).fit(np.arange(20)[:, None])
    grid = spline.grid_.copy()
    output = spline.transform([[np.nan], [spline.reference_], [-1e6], [1e6]])
    np.testing.assert_allclose(output[:2, :-1], 0, atol=1e-14)
    np.testing.assert_array_equal(output[:, -1], [1, 0, 0, 0])
    bounds = spline.transform([[spline.lower_], [spline.upper_]])
    np.testing.assert_allclose(output[2:], bounds, atol=1e-13)
    np.testing.assert_array_equal(spline.grid_, grid)
    np.testing.assert_array_equal(spline.transform([[np.nan]]), output[[0]])


def test_tied_knots_and_fitted_column_names():
    X = pd.DataFrame({"turnover": [0.0] * 8 + [1.0, 2.0]})
    spline = Spline(n_knots=5).set_output(transform="pandas")
    z = spline.fit_transform(X)
    assert len(spline.knots_) == 2
    assert list(z.columns) == [
        "turnover_spline_0",
        "turnover_spline_1",
        "turnover_spline_2",
        "turnover_missing",
    ]
    assert z.shape == (len(X), spline.n_features_out_)
    with pytest.raises(ValueError, match="feature_names_in_"):
        spline.get_feature_names_out(["other"])
    with pytest.raises(ValueError, match="feature names"):
        spline.transform(X.rename(columns={"turnover": "other"}))


def test_clone_and_refit():
    spline = Spline(n_knots=3, asinh_scale=2).fit([[1], [2], [3]])
    fresh = clone(spline)
    assert fresh.get_params() == {"n_knots": 3, "asinh_scale": 2}
    with pytest.raises(NotFittedError):
        fresh.transform([[1]])
    with pytest.raises(NotFittedError):
        fresh.get_feature_names_out()
    assert spline.get_feature_names_out()[-1] == "x0_missing"
    with pytest.raises(ValueError, match="one input feature"):
        spline.get_feature_names_out(["a", "b"])
    assert spline.fit([[9], [10], [11]]) is spline
    assert spline.reference_ == pytest.approx(10)


@pytest.mark.parametrize("n", [True, 1, 3.5, "5"])
def test_invalid_knot_count(n):
    with pytest.raises(ValueError, match="n_knots"):
        Spline(n_knots=n).fit([[1], [2]])


@pytest.mark.parametrize("scale", [True, 0, -1, np.inf, np.nan, "2"])
def test_invalid_asinh_scale(scale):
    with pytest.raises(ValueError, match="asinh_scale"):
        Spline(asinh_scale=scale).fit([[1], [2]])


def test_invalid_training_and_scoring_inputs():
    with pytest.raises(ValueError, match="one numeric column"):
        Spline().fit([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="missing"):
        Spline().fit([[np.nan], [np.nan]])
    with pytest.raises(ValueError, match="distinct knots"):
        Spline().fit([[0]] * 101 + [[1]])
    with pytest.raises(ValueError, match="infinity"):
        Spline().fit([[np.inf], [1]])
    spline = Spline().fit([[0], [1]])
    with pytest.raises(ValueError, match="infinity"):
        spline.transform([[-np.inf]])
    with pytest.raises(ValueError, match="features"):
        spline.transform([[1, 2]])


def test_failed_refit_preserves_previous_schema_and_basis():
    X = pd.DataFrame({"first": [1, 2, 3]})
    spline = Spline().fit(X)
    before = spline.transform(X)
    with pytest.raises(ValueError, match="distinct knots"):
        spline.fit(pd.DataFrame({"second": [2, 2, 2]}))
    np.testing.assert_array_equal(spline.transform(X), before)
    assert spline.get_feature_names_out()[-1] == "first_missing"
    spline.fit(X.to_numpy())
    assert spline.get_feature_names_out()[-1] == "x0_missing"
