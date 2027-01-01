"""Dense likelihood calculations for conditional model comparisons."""

import numpy as np
from scipy import linalg
from scipy.optimize import linprog
from scipy.special import expit


def orthogonal_basis(design):
    """Orthonormal basis of the estimable space, invariant to column units."""
    scale = np.max(np.abs(design), axis=0)
    scale[scale == 0] = 1
    u, s, _ = linalg.svd(design / scale, full_matrices=False)
    if not s.size:
        return u
    rank = np.count_nonzero(s > s[0] * max(design.shape) * np.finfo(float).eps)
    return u[:, :rank]


def _crossproduct(x, weights):
    # Limit temporary storage for a large cohort and many spline columns.
    gram = np.zeros((x.shape[1], x.shape[1]))
    for start in range(0, len(x), 16384):
        part = slice(start, start + 16384)
        gram += x[part].T @ (x[part] * weights[part, None])
    return (gram + gram.T) / 2


def local_df(x, eta, binary, penalty, rank):
    """Trace on an active manifold, allowing aliased parameterizations."""
    if penalty is None:
        return None
    if not np.isfinite(penalty).all():
        return None
    if not np.any(penalty):
        return float(rank)
    weights = expit(eta) * expit(-eta) if binary else np.ones(len(x))
    gram = _crossproduct(x, weights)
    total = gram + penalty
    # Change units in both matrices. A pseudoinverse removes directions
    # simultaneously absent from the fitted values and the penalty.
    scale = np.sqrt(np.diag(total))
    scale[scale == 0] = 1
    units = np.outer(scale, scale)
    try:
        inverse = linalg.pinvh(total / units)
    except (ValueError, np.linalg.LinAlgError):
        return None
    df = np.sum(inverse * (gram / units))
    if not -1e-6 <= df <= rank + 1e-6:
        return None
    return float(np.clip(df, 0, rank))


def _bernoulli_loss(margin):
    return float(np.logaddexp(0, -margin).sum())


def _balanced(signed, residual, score, y):
    """Certify a finite optimum even when fitted probabilities saturate.

    The signed columns are orthonormal. Subtracting the projection of
    a positive vector onto those columns gives balancing weights if
    every component stays positive. The likelihood score normally gives
    this certificate directly.
    """
    witness = residual - signed @ score
    if np.min(witness) > 64 * np.finfo(float).eps:
        return True

    return _margin_certificate(signed, y) == "overlap"


def overlap_at_fit(basis, y, eta):
    """Check balance on the free span, even when other terms are penalized."""
    if not basis.shape[1]:
        return True
    signs = 2 * y - 1
    signed = basis * signs[:, None]
    residual = expit(-eta * signs)
    return _balanced(signed, residual, signed.T @ residual, y)


def _margin_certificate(signed, y):
    """Check all margins or certify balance on the signed orthonormal span."""
    # Maximize the sum of margins subject to nonnegative margins on a
    # subset. Dual multipliers can certify balance on the full sample.
    # Add violated constraints in batches to bound the LP workspace.
    n, p = signed.shape
    minority = np.flatnonzero(y == (y.mean() < 0.5))
    rows = np.union1d(
        minority[:: 1 + len(minority) // 4096], np.arange(0, n, 1 + n // 4096)
    )
    objective = -signed.sum(axis=0)
    for _ in range(12):
        if len(rows) * p > 4_000_000:
            break
        fit = linprog(
            objective,
            A_ub=-signed[rows],
            b_ub=np.zeros(len(rows)),
            bounds=(-1, 1),
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        if not fit.success:
            break
        weights = np.ones(n)
        weights[rows] -= fit.ineqlin.marginals
        # The projection's largest component is bounded by its 2-norm.
        # Verify the balance on all rows, including those outside the LP.
        if np.linalg.norm(signed.T @ weights) < 0.01 * weights.min():
            return "overlap"
        margins = signed @ fit.x
        violated = np.flatnonzero(margins < -1e-9)
        if not len(violated):
            # Reject near-zero directions and do not accept a small negative
            # margin just because the solver's feasibility tolerance allows it.
            tol = 64 * np.finfo(float).eps * max(1, p)
            if margins.min() > tol:
                return "complete"
            if margins.min() >= -tol and margins.max() > 1e-7:
                return "quasi"
            break
        rows = np.union1d(rows, violated[np.argsort(margins[violated])[:2048]])
    return "inconclusive"


def _logistic_mle(q, y):
    """Newton steps on the estimable span. Return None for unstable fits.

    For a finite MLE the signed design must admit strictly positive
    balancing weights. A small score alone can also occur at infinity
    under separation. Check the step and a positive null-space witness.
    """
    if q.shape[1] == 0:
        return np.zeros(len(y))
    signed = q * (2 * y - 1)[:, None]
    margin = np.zeros(len(y))
    loss = _bernoulli_loss(margin)
    for _ in range(80):
        residual = expit(-margin)
        weights = residual * expit(margin)
        info = _crossproduct(signed, weights)
        try:
            factor = np.linalg.cholesky(info)
            score = signed.T @ residual
            step = signed @ linalg.cho_solve((factor, True), score)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(step).all():
            return None
        if np.max(np.abs(step)) <= 1e-7:
            if not _balanced(signed, residual, score, y):
                return None
            return margin * (2 * y - 1)
        for _ in range(32):
            trial = margin + step
            candidate = _bernoulli_loss(trial)
            if candidate <= loss + 1e-14 * max(1, loss):
                margin, loss = trial, candidate
                break
            step *= 0.5
        else:
            return None
    return None


def likelihood(y, binary, basis, eta):
    """Return log likelihood, residual deviance and any failure reason."""
    if eta is None:
        if binary:
            eta = _logistic_mle(basis, y)
            if eta is None:
                return (
                    None,
                    None,
                    (
                        "No stable finite logistic maximum. Check for complete or "
                        "quasi-separation, sparse levels or ill-conditioning."
                    ),
                )
        else:
            eta = basis @ (basis.T @ y)
    if not np.isfinite(eta).all():
        return None, None, "A finite linear predictor is required."
    if binary:
        loss = _bernoulli_loss(eta * (2 * y - 1))
        if not np.isfinite(2 * loss):
            return None, None, "Bernoulli deviance overflowed."
        return -loss, 2 * loss, None
    error = y - eta
    rss = float(error @ error)
    if not np.isfinite(rss) or rss <= (np.finfo(float).eps * 100) ** 2 * (y @ y):
        return None, None, "No finite positive Gaussian residual variance."
    ll = -len(y) * (np.log(2 * np.pi) + 1 + np.log(rss) - np.log(len(y))) / 2
    return float(ll), rss, None
