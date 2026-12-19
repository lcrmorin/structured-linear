"""Shared task names and target inference for supervised models and groupers."""

import numpy as np
from sklearn.utils.multiclass import type_of_target


def validate_task(task):
    if not isinstance(task, str) or task not in (
        "auto",
        "regression",
        "classification",
    ):
        raise ValueError("task must be 'auto', 'regression', or 'classification'.")


def infer_task(target):
    """Infer binary classification or numeric regression from training labels."""
    target_type = type_of_target(target)
    if target_type == "binary" and np.unique(target).size == 2:
        return "classification"
    if (
        target_type in ("binary", "continuous", "multiclass")
        and target.dtype.kind in "iuf"
    ):
        return "regression"
    raise ValueError(
        "Cannot infer a task from y. Supply a binary or numeric target "
        "or choose task='regression' or task='classification' explicitly."
    )
