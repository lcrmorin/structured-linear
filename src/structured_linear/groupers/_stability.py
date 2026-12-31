"""Resampling diagnostics for fitted category partitions."""

from collections import Counter
from numbers import Integral, Real

import numpy as np
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._validation import validate_positive_integer


def _bootstrap_samples(n, groups, n_resamples, rng):
    if groups is None:
        for _ in range(n_resamples):
            yield rng.randint(n, size=n)
        return

    # One draw of an entity includes all its rows, even for unequal cluster sizes.
    groups = np.asarray(groups, dtype=object)
    if groups.shape != (n,):
        raise ValueError("groups must have one entity label per training row.")
    rows = {}
    for i, label in enumerate(groups):
        if not (
            isinstance(label, (str, Integral))
            or isinstance(label, Real)
            and np.isfinite(label)
        ):
            raise ValueError("groups must contain strings or finite numeric labels.")
        rows.setdefault(label, []).append(i)
    units = list(rows.values())
    for _ in range(n_resamples):
        draw = rng.randint(len(units), size=len(units))
        yield np.concatenate([units[i] for i in draw])


def bootstrap_stability(grouper, X, y, *, n_resamples, random_state, groups):
    check_is_fitted(grouper, ["category_map_", "grouping_report_", "category_feature_"])
    validate_positive_integer(n_resamples, "n_resamples")
    rng = check_random_state(random_state)
    X, y = validate_data(
        grouper, X, y, reset=False, dtype=object, ensure_all_finite=False
    )
    column = grouper.category_feature_
    counts = grouper.grouping_report_["category_counts"]
    if Counter(X[:, column]) != counts:
        raise ValueError("Supply the training rows with the original category counts.")

    # X is now an array even when fitted with named DataFrame columns. Lock in
    # the original task so a resample with fewer distinct y values cannot change it.
    template = clone(grouper).set_params(category_feature=column)
    task = getattr(grouper, "task_", None)
    if task is not None:
        template.set_params(task=task)
    categories = list(counts)
    reference = np.array([grouper.category_map_[c] for c in categories])
    joint = np.zeros((len(categories), len(categories)), dtype=np.int64)
    together = np.zeros_like(joint)
    resamples = []
    failed = 0
    for sample in _bootstrap_samples(len(y), groups, n_resamples, rng):
        result = dict(
            selected_group_count=None,
            stop_reason=None,
            adjusted_rand_score=None,
            error=None,
        )
        resamples.append(result)
        try:
            if task == "classification" and np.unique(y[sample]).size != 2:
                raise ValueError("Classification requires exactly two class labels.")
            fitted = clone(template).fit(X[sample], y[sample])
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            failed += 1
            result["error"] = str(error)
            continue

        # IDs depend on first occurrence. Compare partitions only on the
        # categories present in this draw, never via an unknown-category code.
        codes = np.array([fitted.category_map_.get(c, -1) for c in categories])
        present = np.flatnonzero(codes >= 0)
        pairs = np.ix_(present, present)
        joint[pairs] += 1
        together[pairs] += np.equal.outer(codes[present], codes[present])
        report = fitted.grouping_report_
        result["selected_group_count"] = report["selected_group_count"]
        result["stop_reason"] = report["stop_reason"]
        if len(present) >= 2:
            result["adjusted_rand_score"] = float(
                adjusted_rand_score(reference[present], codes[present])
            )

    return dict(
        categories=categories,
        co_membership=np.divide(
            together, joint, where=joint > 0, out=np.full(joint.shape, np.nan)
        ),
        co_membership_counts=together,
        joint_counts=joint,
        n_resamples=int(n_resamples),
        n_successful=int(n_resamples) - failed,
        n_failed=failed,
        resamples=resamples,
    )
