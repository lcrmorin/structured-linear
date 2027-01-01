"""Shared inspection methods without importing plotting libraries at fit time."""

import warnings
from functools import wraps

import numpy as np
from sklearn.exceptions import ConvergenceWarning


def _criteria_settings(model):
    """Only solver settings used when reconstructing the design and curvature."""
    keys = (
        "alpha",
        "l1_ratio",
        "intercepts",
        "intercept_penalty",
        "fusion_mode",
        "fusion_tol",
        "tol",
    )
    return tuple(getattr(model, name, None) for name in keys)


def _record_training(fit):
    """Retain dimensions and options for diagnostics, never the rows."""

    @wraps(fit)
    def wrapped(self, X, y, sample_weight=None):
        result = fit(self, X, y, sample_weight=sample_weight)
        n = y.shape[0] if hasattr(y, "shape") else np.asarray(y).shape[0]
        self._criteria_training = (
            int(n),
            sample_weight is not None,
            _criteria_settings(self),
        )
        return result

    return wrapped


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
    def information_criteria(self, X, y, *, method="refit"):
        """Inspect the fixed structure or fitted penalty on the training rows."""
        from .selection import information_criteria

        return information_criteria(self, X, y, method=method)

    def effective_degrees_of_freedom(self, X, y):
        """Return the fitted local trace on the training rows, when supported."""
        from .selection import effective_degrees_of_freedom

        return effective_degrees_of_freedom(self, X, y)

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
