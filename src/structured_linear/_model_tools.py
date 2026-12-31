"""Shared inspection methods without importing plotting libraries at fit time."""

import warnings

from sklearn.exceptions import ConvergenceWarning


def _fit_lasso(model, design, y, weight):
    # sklearn Lasso reports a missed tolerance via warning, not a status
    # attribute. Keep the warning visible and honor the caller's filters.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(design, y, sample_weight=weight)
    for warning in caught:
        warnings.warn(warning.message, stacklevel=3)
    return not any(issubclass(w.category, ConvergenceWarning) for w in caught)


def _report(model, iterations, converged, reason=None):
    """Report solver status without inferring convergence from iteration count."""
    return dict(
        converged=bool(converged),
        n_iter=int(iterations),
        max_iter=int(model.max_iter),
        tol=float(model.tol),
        stop_reason=reason or ("solver_success" if converged else "solver_failure"),
    )


class _ModelTools:
    def summary(self):
        """Return model complexity, task and available convergence diagnostics."""
        from .inspection import summary

        return summary(self)

    def plot_coefficients(self, *, feature=None, ax=None):
        """Plot fitted coefficients, optionally restricting to one feature."""
        from .inspection import plot_coefficients

        return plot_coefficients(self, feature=feature, ax=ax)


class _PenaltyTools(_ModelTools):
    def fit_path(self, X, y, alphas, sample_weight=None):
        """Fit independent clones in penalty order, leaving this estimator unchanged."""
        from .inspection import fit_path

        return fit_path(self, X, y, alphas, sample_weight=sample_weight)
