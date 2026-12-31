"""Training-only conditional maps for individual predictors or blocks."""

from collections.abc import Mapping

import numpy as np

from ..groupers._conditional import _pilots, _signatures, _ward
from ..groupers._report import grouping_result
from ..groupers._validation import validate_group_count
from ._routing import _column


def fit_slope_groups(spec, x, target, categories, codes, task, names, column, basis_columns):
    """Fit full pilots once. Compare only the centered contribution of each block."""
    if not isinstance(spec, Mapping):
        raise TypeError("slope_groups must map predictor names or indices to group counts.")
    width = len(basis_columns) + 1
    keys = [names[i] if len(names) else i for i in range(width) if i != column]
    if len(set(keys)) != len(keys):
        raise ValueError("slope_groups requires unique predictor names.")
    blocks, used = [], set()
    for block, count in spec.items():
        features = block if isinstance(block, tuple) else (block,)
        if not features:
            raise ValueError("A slope_groups block cannot be empty.")
        validate_group_count(count, len(categories))
        indices = []
        for feature in features:
            index = _column(feature, names, width, name="slope_groups predictor")
            if index == column:
                raise ValueError("slope_groups cannot include the category_feature.")
            if index in used:
                raise ValueError("A predictor can occur only once in slope_groups.")
            used.add(index)
            indices.append(index - int(index > column))
        if count > 1:
            blocks.append((sorted(indices), int(count)))

    maps = {key: dict.fromkeys(categories, 0) for key in keys}
    reports = {}
    if blocks:
        z, intercepts, slopes, pilots = _pilots(
            x, target, categories, codes, task, 1.0, np.zeros(x.shape[1]), "pooled"
        )
        counts = np.bincount(codes)
        for indices, k in blocks:
            expanded = [j for i in indices for j in basis_columns[i]]
            signatures = _signatures(
                z[:, expanded], intercepts, slopes[:, expanded], pilots, "slopes"
            )
            partition, merges = _ward(signatures, counts, k)
            mapping, report = grouping_result(
                categories, counts, partition, merges,
                requested_group_count=k, selection="fixed",
                stop_reason="requested_group_count", task=task, mode="slopes",
                cost_metric=("weighted_logit_dispersion_increase" if task == "classification"
                             else "weighted_prediction_dispersion_increase"),
                predictors=[keys[i] for i in indices], pilots=pilots, alpha=1.0,
                on_single_class="pooled",
            )
            for i in indices:
                maps[keys[i]] = mapping.copy()
                reports[keys[i]] = report
    return maps, reports
