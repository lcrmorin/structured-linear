"""Reuse an externally specified category partition without learning from y."""

from collections import Counter
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from ._transformers import _CategoryGrouper


class FixedGrouper(_CategoryGrouper):
    """Apply a supplied category map, ignoring the target.

    Parameters
    ----------
    mapping : mapping
        String or finite numeric labels mapped to nonnegative integer IDs.
        Standalone transforms retain every supplied ID. Within Pliable and
        GroupedModel, only categories in the training fold are active and
        active IDs are renumbered consecutively from zero in sorted order.
    category_feature : str or int, default=-1
        Category column name or position.
    handle_unknown : {"error", "use_encoded_value"}, default="error"
        Policy for labels outside the fitted map during transformation.
        An enclosing model applies its own fallback policy at prediction.
    unknown_value : int, default=-1
        Negative integer emitted with handle_unknown="use_encoded_value".
    keep_original : bool, default=False
        Append the codes instead of replacing the category column.

    Attributes
    ----------
    category_map_ : dict
        Assignments used by transform.
    grouping_report_ : dict
        Includes category counts, group_ids, source_group_ids and groups
        in the same group order. No merges or inferred stability are reported.
    """

    _supervised = False

    def __init__(
        self,
        mapping,
        *,
        category_feature=-1,
        handle_unknown="error",
        unknown_value=-1,
        keep_original=False,
    ):
        self.mapping = mapping
        self.category_feature = category_feature
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.keep_original = keep_original

    def fit(self, X, y=None):
        """Validate the schema and copy the supplied partition without fitting y."""
        return self._fit_map(X, observed_only=False)

    def _fit_observed(self, X, y):
        # Models need dense indices with positive training support for every ID.
        return self._fit_map(X, observed_only=True)

    def _fit_map(self, X, *, observed_only):
        schema, column, X, _ = self._prepare_fit(X, None)
        if not isinstance(self.mapping, Mapping) or not self.mapping:
            raise ValueError("mapping must be a nonempty category map.")
        source = {}
        for label, code in self.mapping.items():
            if not (
                isinstance(label, (str, Integral))
                or isinstance(label, Real)
                and np.isfinite(label)
            ):
                raise ValueError("Category labels must be strings or finite numbers.")
            if (
                isinstance(code, bool)
                or not isinstance(code, Integral)
                or not 0 <= code <= 2**53
            ):
                raise ValueError("Group IDs must be nonnegative integers up to 2**53.")
            source[label] = int(code)

        counts = Counter(X[:, column])
        missing = counts.keys() - source.keys()
        if missing and (observed_only or self.handle_unknown == "error"):
            raise ValueError(f"Unknown category {next(iter(missing))!r}.")
        if observed_only:
            source = {label: source[label] for label in counts}

        original = sorted(set(source.values()))
        ids = list(range(len(original))) if observed_only else original.copy()
        recode = dict(zip(original, ids))
        mapping = {label: recode[code] for label, code in source.items()}
        members = {code: [] for code in ids}
        for label, code in mapping.items():
            members[code].append(label)
        report = {
            "selection": "supplied",
            "stop_reason": "fixed_mapping",
            "groups": list(members.values()),
            "group_ids": ids,
            "source_group_ids": original,
            "selected_group_count": len(ids),
            "category_counts": {label: counts[label] for label in mapping},
            "unknown_count": sum(counts[label] for label in missing),
            "merges": [],
        }
        return self._finish_fit(schema, column, mapping, report)
