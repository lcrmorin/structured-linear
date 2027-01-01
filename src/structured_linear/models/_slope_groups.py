"""Training-only conditional maps for individual predictors or blocks."""

from collections.abc import Mapping

import numpy as np

from ..groupers._conditional import _pilots, _signatures, _ward
from ..groupers._consensus import ConsensusGroups, _combine
from ..groupers._joint import JointGroups, _joint_partition
from ..groupers._report import grouping_result
from ..groupers._validation import validate_group_count
from ._routing import _column


def _partition(pilot, expanded, counts, k):
    z, intercepts, slopes, records = pilot
    signatures = _signatures(
        z[:, expanded], intercepts, slopes[:, expanded], records, "slopes"
    )
    return _ward(signatures, counts, k)


def _resampled_maps(
    x, target, categories, codes, task, blocks, n_resamples, seed, counts
):
    """Reuse a single multivariate pilot per draw for all requested blocks."""
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(codes == i) for i in range(len(categories))]
    sample = np.empty_like(codes)
    pooled = dict.fromkeys(categories, 0)
    draws = [[] for _ in blocks]
    redraws = 0
    for _ in range(n_resamples):
        for _attempt in range(100):
            for ids in rows:
                sample[ids] = rng.choice(ids, size=len(ids))
            y = target[sample]
            if task != "classification" or y.min() != y.max():
                break
            redraws += 1
        else:
            raise ValueError("Could not draw a sample containing both classes.")

        pilot = _pilots(
            x[sample], y, categories, codes, task, 1.0, np.zeros(x.shape[1]), "pooled"
        )
        for record in pilot[3]:
            if record["status"] == "pooled_single_class":
                pooled[record["category"]] += 1
        for (_, expanded, k), result in zip(blocks, draws):
            partition, _ = _partition(pilot, expanded, counts, k)
            membership = np.empty(len(categories), dtype=int)
            for group, members in enumerate(partition):
                membership[list(members)] = group
            result.append(membership)

    for (indices, _, k), partitions in zip(blocks, draws):
        mapping, report = _combine(
            categories, partitions, k, counts=counts, task=task, mode="slopes",
            alpha=1.0, on_single_class="pooled", pooled_counts=pooled.copy(),
            random_state=None if seed is None else int(seed), redraws=redraws,
        )
        yield indices, mapping, report


def fit_slope_groups(spec, x, target, categories, codes, task, names, column, basis_columns):
    """Fit full pilots once per sample and compare centered block contributions."""
    if not isinstance(spec, Mapping):
        raise TypeError("slope_groups must map predictor names or indices to group counts.")
    width = len(basis_columns) + 1
    keys = [names[i] if len(names) else i for i in range(width) if i != column]
    if len(set(keys)) != len(keys):
        raise ValueError("slope_groups requires unique predictor names.")
    blocks, joint, resampled, used = [], [], {}, set()
    for block, setting in spec.items():
        features = block if isinstance(block, tuple) else (block,)
        if not features:
            raise ValueError("A slope_groups block cannot be empty.")
        consensus = isinstance(setting, ConsensusGroups)
        count = (
            setting.n_groups if isinstance(setting, (ConsensusGroups, JointGroups))
            else setting
        )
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
        if isinstance(setting, JointGroups):
            # Preserve tuple order for positional weights and limits.
            joint.append((indices, setting))
        elif count > 1:
            indices.sort()
            expanded = [j for i in indices for j in basis_columns[i]]
            batch = blocks
            if consensus:
                config = (setting.n_resamples, setting.random_state)
                batch = resampled.setdefault(config, [])
            batch.append((indices, expanded, int(count)))

    maps = {key: dict.fromkeys(categories, 0) for key in keys}
    reports = {}
    counts = np.bincount(codes)

    def store(indices, mapping, report):
        report["predictors"] = [keys[i] for i in indices]
        for i in indices:
            maps[keys[i]] = mapping.copy()
            reports[keys[i]] = report

    if blocks or joint:
        pilot = _pilots(
            x, target, categories, codes, task, 1.0, np.zeros(x.shape[1]), "pooled"
        )
        for indices, expanded, k in blocks:
            partition, merges = _partition(pilot, expanded, counts, k)
            mapping, report = grouping_result(
                categories, counts, partition, merges,
                requested_group_count=k, selection="fixed",
                stop_reason="requested_group_count", task=task, mode="slopes",
                cost_metric=("weighted_logit_dispersion_increase" if task == "classification"
                             else "weighted_prediction_dispersion_increase"),
                pilots=pilot[3], alpha=1.0, on_single_class="pooled",
            )
            store(indices, mapping, report)
        for indices, config in joint:
            mapping, report = _joint_partition(
                config, pilot, [keys[i] for i in indices],
                [list(basis_columns[i]) for i in indices], categories, counts, task,
            )
            store(indices, mapping, report)
    for (n_resamples, seed), batch in resampled.items():
        for indices, mapping, report in _resampled_maps(
            x, target, categories, codes, task, batch, n_resamples, seed, counts
        ):
            store(indices, mapping, report)
    return maps, reports
