"""Checks on conditional support, equality constraints and local curvature."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from structured_linear import CategoryFusion, DataSharedLasso, FusedScorecard
from structured_linear._criteria_structured import structured_design


@pytest.mark.parametrize("classification", [False, True])
def test_shared_lasso_design_uses_selected_deviations(classification):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(240, 2))
    group = np.repeat([2, 0, 1], 80)
    X = np.column_stack((x[:, 0], group, x[:, 1]))
    y = 2 * x[:, 0] + np.where(group == 0, -3, 0) * x[:, 1] + rng.normal(size=len(X))
    y = np.where(y > 0, "yes", "no") if classification else y
    model = DataSharedLasso(segment_feature=1, alpha=0.02, deviation_weight=0.8)
    est = model.fit(X, y).estimator_
    design, penalty, count, _ = structured_design(est, X, fitted=True)
    coefficients = np.r_[est.shared_coef_, est.segment_deviations_.ravel()]
    assert len(coefficients) > count - 1 > 0
    assert np.any(est.segment_deviations_ != 0)
    expected = est.decision_function(X) if classification else est.predict(X)
    assert_allclose(
        design @ np.r_[est.intercept_, coefficients[coefficients != 0]], expected
    )
    assert_allclose(penalty, np.zeros((count, count)))
    with pytest.raises(ValueError, match="training rows"):
        structured_design(est, X[:-80])


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("alpha", [0.01, 5.0])
def test_scorecard_uses_only_remaining_adjacent_boundaries(classification, alpha):
    levels = [4, 1, 3, 2]
    X = np.column_stack((np.repeat(levels, 12), np.zeros(48)))
    y = np.array([3, 3, 9, 6]).repeat(12)
    if classification:
        y = np.tile(np.arange(12), 4) < y
    est = FusedScorecard(
        task="classification" if classification else "regression",
        bin_order=[levels, [0]],
        alpha=alpha,
    ).fit(X, y)
    design, penalty, count, _ = structured_design(est, X, fitted=True)
    assert count == (1 if alpha == 5 else 3)
    assert design.shape == (len(y), count)
    jumps = np.diff(est.bin_scores_[0])
    expected = est.decision_function(X) if classification else est.predict(X)
    assert_allclose(
        design @ np.r_[est.intercept_, jumps[jumps != 0]], expected, atol=1e-12
    )
    assert_allclose(penalty, 0)
    with pytest.raises(ValueError, match="bin code"):
        structured_design(est, [[7, 0]])


@pytest.mark.parametrize("mode, width", [("full", 3), ("slopes", 5), ("intercepts", 7)])
def test_partial_fusion_design_keeps_coefficients_outside_penalty(mode, width):
    rng = np.random.default_rng(10)
    x = np.tile(rng.normal(size=(30, 2)), (3, 1))
    codes = np.repeat(np.arange(3), 30)
    X = np.column_stack((x, codes))
    y = 0.4 * codes + (codes + 1) * x[:, 0] + x[:, 1]
    est = CategoryFusion(task="regression", fusion_mode=mode, alpha=2).fit(X, y)
    assert est.n_clusters_ == 1
    design, penalty, count, _ = structured_design(est, X)
    assert penalty is None and count == width
    assert np.linalg.matrix_rank(design) == width
    predicted = est.predict(X)
    reconstructed = design @ np.linalg.lstsq(design, predicted, rcond=None)[0]
    assert_allclose(reconstructed, predicted, atol=1e-6)


def test_fusion_local_trace_matches_finite_differences():
    # The two nearly identical segments fuse. Both edges to the third
    # segment contribute to the Hessian on this partition.
    x = np.tile([-1.0, 0.0, 1.0], 3)
    codes = np.repeat([0, 1, 2], 3)
    X = np.column_stack((x, codes))
    y = 0.01 * codes + x + (codes == 2) * (2 - x)

    def fit(target):
        return CategoryFusion(task="regression", alpha=0.03, tol=1e-10).fit(X, target)

    est = fit(y)
    assert est.converged_ and est.n_clusters_ == 2
    design, penalty, count, _ = structured_design(est, X, fitted=True)
    gram = design.T @ design
    edf = np.trace(np.linalg.solve(gram + penalty, gram))
    assert count - 1 < edf < count
    step = 1e-4
    trace = sum(
        (fit(y + delta).predict(X)[i] - fit(y - delta).predict(X)[i]) / (2 * step)
        for i, delta in enumerate(step * np.eye(len(y)))
    )
    assert edf == pytest.approx(trace, abs=1e-5)


def test_fusion_reporting_threshold_can_force_artificial_clusters():
    X = np.array([[-1, "A"], [1, "A"], [-1, "B"], [1, "B"]], dtype=object)
    est = CategoryFusion(task="regression", fusion_tol=100).fit(X, [-1, 1, 2, 4])
    assert est.n_clusters_ == 1
    design, penalty, _, warnings = structured_design(est, X, fitted=True)
    assert design.shape == (4, 2)
    assert penalty is None
    assert any("unequal" in message for message in warnings)


def test_logistic_intercept_fusion_has_only_scalar_differences():
    X = np.column_stack((np.tile([-1, 1], 40), np.repeat([0, 1], 40)))
    y = np.tile(np.arange(20), 4) < np.repeat([3, 5, 15, 17], 20)
    est = CategoryFusion(
        task="classification", fusion_mode="intercepts", alpha=0.02
    ).fit(X, y)
    assert est.converged_ and est.n_clusters_ == 2
    design, penalty, count, _ = structured_design(est, X, fitted=True)
    assert count == 4
    assert_allclose(penalty, np.zeros((count, count)))
    coefficients = np.r_[est.intercept_, est.coef_.ravel()]
    assert_allclose(design @ coefficients, est.decision_function(X))
