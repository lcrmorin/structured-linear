"""Numerical checks for the fixed structures and local derivative of Pliable."""

import numpy as np
import pytest
from sklearn.base import clone

from structured_linear import ConditionalEffectGrouper, Pliable, Spline
from structured_linear._criteria_pliable import _active, pliable_design
from structured_linear.inspection import _fitted


@pytest.mark.parametrize("classification", [False, True])
def test_spline_design_keeps_fixed_routes_and_shared_flags(classification):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(500, 4)).astype(object)
    X[:, 1] = np.repeat(list("ABCDE"), 100)
    X[::7, 0] = np.nan
    y = rng.normal(size=len(X))
    if classification:
        y = np.where(y > 0, "yes", "no")
    est = _fitted(
        Pliable(
            category_feature=1,
            intercepts="category",
            intercept_penalty=1 / len(X),
            splines={0: Spline(), 2: Spline(n_knots=3)},
            slope_groups={0: 3, 3: 2},
            alpha=0.005,
            handle_unknown="shared",
        ).fit(X, y)
    )
    # Five intercepts, three first-spline copies and one second spline,
    # two common missing flags (one absent), two slopes for predictor 3.
    expected = 5 + 3 * 6 + 4 + 2 + 2
    design, _, active, _ = pliable_design(est, X)
    assert design.shape[1] == expected
    assert np.linalg.matrix_rank(design) == expected - 1
    local, penalty, count, _ = pliable_design(est, X, fitted=True)
    assert local.shape[1] == active == count
    assert np.linalg.eigvalsh(penalty).min() >= -1e-10
    eta = est.decision_function(X) if classification else est.predict(X)
    for matrix in [design, local]:
        projected = matrix @ np.linalg.lstsq(matrix, eta, rcond=None)[0]
        np.testing.assert_allclose(projected, eta, atol=1e-10)
    X[0, 1] = "unknown"
    with pytest.raises(ValueError, match="training rows"):
        pliable_design(est, X)


@pytest.mark.parametrize(
    "intercepts, n_intercepts", [("shared", 1), ("group", 2), ("category", 4)]
)
def test_grouper_intercept_policy_and_padding(intercepts, n_intercepts):
    rng = np.random.default_rng(7)
    values = rng.normal(size=(120, 2))
    X = np.column_stack((values.astype(object), np.repeat(list("ABCD"), 30)))
    y = values[:, 0] + rng.normal(size=120)
    est = _fitted(
        Pliable(
            category_feature=-1,
            intercepts=intercepts,
            grouper=ConditionalEffectGrouper(mode="slopes", n_groups=2),
            alpha=10,
        ).fit(X, y)
    )
    design, _, active, _ = pliable_design(est, X)
    # Large L1 and group penalties remove every slope from the fitted model.
    # The unpenalized conditional refit still represents both slope groups.
    assert design.shape == (120, n_intercepts + 2 * 2)
    assert active == 1 + (n_intercepts if n_intercepts > 1 else 0)


@pytest.mark.parametrize("nominal", [False, True])
def test_pliable_local_derivative_matches_perturbed_fits(nominal):
    rng = np.random.default_rng(43)
    X = rng.normal(size=(120, 3))
    x, z, w = X.T
    if nominal:
        # Fixed category map, with both ridge offsets and nested norms.
        X = X[:, :2].astype(object)
        X[:, 1] = np.repeat(list("ABC"), 40)
        y = x * np.repeat([2, -1.5, 0.6], 40) + np.repeat([1.2, 0.5, -0.5], 40)
        options = {"category_feature": 1, "intercept_penalty": 0.15}
    else:
        y = x + 2 * x * z - 1.5 * x * w + 0.2 * z
        options = {"modifier_features": [2, 1], "fit_intercept": False}
    y += rng.normal(scale=0.2, size=len(X))
    model = Pliable(alpha=0.04, tol=1e-11, **options)
    est = _fitted(model.fit(X, y))
    design, penalty, _, _ = pliable_design(est, X, fitted=True)
    delta = rng.normal(size=len(y))
    response = design @ np.linalg.pinv(design.T @ design + penalty) @ design.T @ delta
    step = 1e-4
    high = clone(model).fit(X, y + step * delta).predict(X)
    low = clone(model).fit(X, y - step * delta).predict(X)
    np.testing.assert_allclose(response, (high - low) / (2 * step), atol=2e-6)


def test_pliable_active_faces():
    np.testing.assert_array_equal(_active(0, [0, 2], 1, 0), [True, True, True])
    np.testing.assert_array_equal(_active(0, [0, 2], 1, 1), [True, False, True])
    np.testing.assert_array_equal(_active(0, [0, 0], 0, 1), [True, False, False])
    np.testing.assert_array_equal(_active(0, [0, 0], 1, 0), [False, False, False])
    np.testing.assert_array_equal(_active(2, [0, 0], 1, 0), [True, False, False])


def test_logistic_ridge_intercepts_have_fractional_local_degrees_of_freedom():
    from structured_linear._criteria_likelihood import local_df

    # Each category has the same 1/4 event rate and the same information.
    # The common intercept is free even when all offsets are strongly shrunk.
    X = np.empty((60, 2), dtype=object)
    X[:, 0] = np.repeat(list("ABC"), 20)
    X[:, 1] = np.tile(np.arange(20), 3)
    y = np.tile([0, 0, 0, 1], 15)
    est = _fitted(
        Pliable(category_feature=0, intercept_penalty=0.02, alpha=100).fit(X, y)
    )
    design, penalty, count, _ = pliable_design(est, X, fitted=True)
    assert count == 4
    eta = est.decision_function(X)
    info = 20 * 0.25 * 0.75
    expected = 1 + 2 * info / (info + len(X) * est.intercept_penalty)
    assert local_df(design, eta, True, penalty, 3) == pytest.approx(expected)


def test_no_intercept_no_active_rows():
    X = np.arange(20).reshape(-1, 2)
    est = _fitted(Pliable(alpha=500, fit_intercept=False).fit(X, np.arange(10.0)))
    design, penalty, count, _ = pliable_design(est, X, fitted=True)
    assert design.shape == (10, 0)
    assert count == 0
    assert penalty.shape == (0, 0)
    assert pliable_design(est, X)[0].shape == (10, 2)
