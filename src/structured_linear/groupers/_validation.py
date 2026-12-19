"""Common input checks for category groupers."""

from numbers import Integral, Real

import numpy as np


def grouping_inputs(x, y, categories, *, allow_missing_predictors=False):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    categories = np.asarray(categories, dtype=object)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError("x must be a nonempty two-dimensional predictor matrix")
    if y.shape != (len(x),) or categories.shape != (len(x),):
        raise ValueError("y and categories must have one entry per row of x")
    if not np.isfinite(y).all():
        raise ValueError("y must contain finite values")
    if not allow_missing_predictors and not np.isfinite(x).all():
        raise ValueError("x must contain finite values")

    codes_by_label = {}
    codes = []
    for label in categories:
        if not (
            isinstance(label, (str, Integral))
            or isinstance(label, Real)
            and np.isfinite(label)
        ):
            raise ValueError("category labels must be strings or finite numbers")
        codes.append(codes_by_label.setdefault(label, len(codes_by_label)))
    return x, y, list(codes_by_label), np.asarray(codes, dtype=int)


def validate_positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_group_count(value, category_count):
    validate_positive_integer(value, "n_groups")
    if value > category_count:
        raise ValueError("n_groups cannot exceed the number of categories")
