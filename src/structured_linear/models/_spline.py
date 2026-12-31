"""One training-fitted spline block for a numeric predictor."""

from copy import copy
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import SplineTransformer
from sklearn.utils.validation import check_is_fitted, validate_data


class Spline(TransformerMixin, BaseEstimator):
    """Expand one column into centered cubic splines and a missing indicator.

    Fit on the training rows only. Observed values are clipped at their
    1st and 99th percentiles. Quantile knots, the median and basis standard
    deviations use those clipped values. Each basis column is centered at
    the median and divided by its standard deviation, floored at 0.05.

    Parameters
    ----------
    n_knots : int, default=5
        Number of training quantiles, including both endpoints. Tied knots
        are combined. At least two distinct knots are required.
    asinh_scale : float or None, default=None
        If positive, apply arcsinh(x / asinh_scale) before computing quantiles.
        The default uses the original scale.

    Attributes
    ----------
    knots_ : ndarray
        Distinct knots on the transformed scale.
    center_, scale_ : ndarray
        Basis values at the training median and column scaling factors.
    lower_, reference_, upper_ : float
        Clipping limits and median expressed in the original input units.
    grid_ : ndarray
        Sorted plotting points in original units over the clipped range.
    n_features_out_ : int
        Number of basis columns plus one for the missing indicator.
    """

    def __init__(self, *, n_knots=5, asinh_scale=None):
        self.n_knots = n_knots
        self.asinh_scale = asinh_scale

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def fit(self, X, y=None):
        """Learn the basis from a single numeric column, ignoring NaNs."""
        if not isinstance(self.n_knots, Integral) or self.n_knots < 2:
            raise ValueError("n_knots must be an integer of at least two.")
        scale = self.asinh_scale
        if scale is not None and (
            isinstance(scale, bool)
            or not isinstance(scale, Real)
            or not np.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("asinh_scale must be a positive finite number or None.")

        # A failed refit must leave the previous input schema and basis aligned.
        schema = copy(self)
        values = validate_data(schema, X, dtype=float, ensure_all_finite="allow-nan")
        if values.shape[1] != 1:
            raise ValueError("Spline expects exactly one numeric column.")
        observed = values[~np.isnan(values)]
        if not observed.size:
            raise ValueError("Spline cannot fit an entirely missing column.")
        if scale is not None:
            with np.errstate(over="ignore"):
                observed = np.arcsinh(observed / scale)
            if not np.isfinite(observed).all():
                raise ValueError("asinh_scale is too small for the observed values.")

        low, high = np.quantile(observed, [0.01, 0.99])
        trained = observed.clip(low, high)
        median = np.median(trained)
        knots = np.unique(np.quantile(trained, np.linspace(0, 1, self.n_knots)))
        if len(knots) < 2:
            raise ValueError("Spline requires two distinct knots after clipping.")

        basis = SplineTransformer(
            degree=3, knots=knots[:, None], include_bias=False, extrapolation="constant"
        ).set_output(transform="default")
        columns = basis.fit_transform(trained[:, None])
        # Include the observed quantiles and sample the tails between sparse values.
        grid = np.r_[
            np.quantile(observed, np.linspace(0.01, 0.99, 197)),
            np.linspace(low, high, 241),
            median,
            knots,
        ]
        anchors = np.array([low, median, high])
        if scale is not None:
            grid = np.sinh(grid) * scale
            anchors = np.sinh(anchors) * scale

        self.n_features_in_ = schema.n_features_in_
        if hasattr(schema, "feature_names_in_"):
            self.feature_names_in_ = schema.feature_names_in_
        else:
            self.__dict__.pop("feature_names_in_", None)
        self.lower_, self.reference_, self.upper_ = anchors
        self.grid_ = np.unique(grid)
        self.knots_ = knots
        self.basis_ = basis
        self._asinh_scale = scale
        self._median = median
        self.center_ = basis.transform([[median]])[0]
        self.scale_ = np.maximum(columns.std(axis=0), 0.05)
        self.n_features_out_ = columns.shape[1] + 1
        return self

    def transform(self, X):
        """Return basis columns followed by a flag for median-imputed NaNs."""
        check_is_fitted(self, "basis_")
        values = validate_data(
            self, X, reset=False, dtype=float, ensure_all_finite="allow-nan"
        )
        missing = np.isnan(values)
        if self._asinh_scale is not None:
            with np.errstate(over="ignore"):
                values = np.arcsinh(values / self._asinh_scale)
        clipped = np.where(
            missing, self._median, values.clip(self.knots_[0], self.knots_[-1])
        )
        columns = (self.basis_.transform(clipped) - self.center_) / self.scale_
        return np.column_stack((columns, missing))

    def get_feature_names_out(self, input_features=None):
        """Return names for the basis columns and the trailing missing flag."""
        check_is_fitted(self, "basis_")
        fitted = getattr(self, "feature_names_in_", None)
        if input_features is None:
            input_features = ["x0"] if fitted is None else fitted
        input_features = np.asarray(input_features, dtype=object)
        if input_features.shape != (1,) or not isinstance(input_features[0], str):
            raise ValueError("Provide one input feature name.")
        if fitted is not None and not np.array_equal(fitted, input_features):
            raise ValueError("input_features must match feature_names_in_.")
        name = input_features[0]
        return np.array(
            [f"{name}_spline_{i}" for i in range(self.n_features_out_ - 1)]
            + [f"{name}_missing"],
            dtype=object,
        )
