"""Independent checks for statistical identities across fitted model components."""

import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.base import clone

from structured_linear import Pliable, Spline, calibration_table


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_weighted_spline_reference_and_stationarity(task):
    """Check derivatives of the fitted scores without using the solver internals."""
    rng = np.random.default_rng(42)
    sectors = np.repeat(np.arange(4), [40, 50, 60, 90])
    x = 1000 * np.sinh(rng.normal(size=len(sectors)))
    signal = 0.5 * (sectors - 2) + np.where(sectors < 2, 2, -2) * np.tanh(x / 1000)
    x[::9] = np.nan
    signal[::9] = 1.0
    binary = task == "classification"
    if binary:
        y = rng.binomial(1, expit(signal))
    else:
        y = signal + rng.normal(scale=0.25, size=len(x))
    weights = rng.uniform(0.5, 2, len(x))
    X = np.column_stack([x, sectors])
    fit = Pliable(
        task=task,
        category_feature=1,
        splines={0: Spline(asinh_scale=1000)},
        slope_groups={0: 2},
        intercepts="category",
        alpha=0.006,
        l1_ratio=0.35,
        intercept_penalty=0.037,
        tol=1e-8,
    ).fit(X, y, sample_weight=weights)
    assert fit.converged_
    score = fit.decision_function if binary else fit.predict

    # The reference is on the transformed scale before conversion back to x.
    reference = 1000 * np.sinh(np.nanmedian(np.arcsinh(x / 1000)))
    anchors = np.column_stack([np.full(4, reference), np.arange(4)])
    baselines = fit.category_intercepts_
    np.testing.assert_allclose(score(anchors), baselines, atol=1e-12)

    eta = score(X)
    mu = expit(eta) if binary else eta
    grad = weights * (mu - y) / weights.sum()
    offsets = baselines - fit.intercept_
    # Common intercept is free. Each sector offset gets its own ridge term.
    assert abs(grad.sum()) < 1e-7
    np.testing.assert_allclose(
        np.bincount(sectors, weights=grad), -fit.intercept_penalty * offsets, atol=1e-7
    )

    # Scaling the entire slope vector by t > 0 scales its penalty by t.
    # At t=1 the loss derivative must cancel that penalty, even at zero terms.
    theta = fit.interaction_coef_
    assert np.any(theta)
    joint = np.column_stack([fit.coef_, theta])
    norms = np.linalg.norm(joint, axis=1) + np.linalg.norm(theta, axis=1)
    penalty = fit.alpha * (
        (1 - fit.l1_ratio) * norms.sum() + fit.l1_ratio * np.abs(theta).sum()
    )
    assert grad @ (eta - baselines[sectors]) == pytest.approx(-penalty, abs=1e-7)


def test_entity_bootstrap_matches_manual_refits_with_variable_group_sizes():
    """Rebuild the co-membership numerator as well as the joint denominator."""
    rng = np.random.default_rng(42)
    firm = np.repeat(np.arange(6), [9, 15, 12, 10, 14, 18])
    sector = np.array([0, 1, 2, 3, 1, 2])[firm]
    x = rng.normal(size=len(firm))
    X = np.column_stack([x, sector])
    # Some firms in the same sector have opposite slopes.
    y = x * np.array([-2, -2, -1, 2, 2, 1])[firm] + rng.normal(scale=0.25, size=len(x))
    model = Pliable(
        task="regression", category_feature=1, slope_groups={0: 2}, alpha=0.02
    ).fit(X, y)
    report = model.stability_report(
        X, y, by=0, groups=firm, n_resamples=10, random_state=8
    )
    assert report["n_failed"] == 0
    joint = np.zeros((4, 4), dtype=int)
    together = np.zeros_like(joint)
    for draw in np.random.RandomState(8).randint(6, size=(10, 6)):
        rows = np.concatenate([np.flatnonzero(firm == unit) for unit in draw])
        mapping = clone(model).fit(X[rows], y[rows]).slope_maps_[0]
        for a in np.unique(sector[rows]):
            for b in np.unique(sector[rows]):
                joint[a, b] += 1
                together[a, b] += mapping[a] == mapping[b]
    assert np.any((together > 0) & (together < joint))
    np.testing.assert_array_equal(report["joint_counts"], joint)
    np.testing.assert_array_equal(report["co_membership_counts"], together)
    np.testing.assert_allclose(report["co_membership"], together / joint)


@pytest.mark.parametrize("slope", [1.35, -1.35])
def test_calibration_slope_and_event_balance_on_unequal_strata(slope):
    """Construct exact logits including a free intercept and a reversed score."""
    n = np.array([100, 30, 50, 45])
    counts = np.array([1, 1, 4, 10])
    y = np.concatenate([np.arange(size) < k for size, k in zip(n, counts)])
    scores = (logit(np.repeat(counts / n, n)) - 0.53) / slope
    report = calibration_table(y, expit(scores))
    assert report["calibration_slope"] == pytest.approx(slope, abs=1e-6)
    # The offset-only calibration instead fixes the slope at one.
    calibrated = expit(scores + report["calibration_intercept"])
    assert calibrated.sum() == pytest.approx(counts.sum(), abs=1e-9)
