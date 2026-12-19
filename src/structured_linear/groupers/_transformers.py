"""Supervised category grouping transformers for scikit-learn pipelines."""

from copy import deepcopy
from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from ._gaussian import group_categories
from ._profile import group_response_profiles


class _CategoryGrouper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        tags.input_tags.string = True
        return tags

    def fit(self, X, y):
        """Learn a category map from the predictors and response in X and y."""
        if self.handle_unknown not in ("error", "use_encoded_value"):
            raise ValueError("handle_unknown must be 'error' or 'use_encoded_value'.")
        if self.handle_unknown == "use_encoded_value" and (
            isinstance(self.unknown_value, bool)
            or not isinstance(self.unknown_value, Integral)
            or self.unknown_value >= 0
            or int(self.unknown_value) < -(2**53)
        ):
            raise ValueError(
                "unknown_value must be a negative integer representable exactly as float64."
            )
        X, y = validate_data(self, X, y, dtype=object, ensure_all_finite=False)
        category_feature = self.category_feature
        if isinstance(category_feature, str):
            names = list(getattr(self, "feature_names_in_", ()))
            if names.count(category_feature) != 1:
                raise ValueError("category_feature must name a unique input column.")
            column = names.index(category_feature)
        elif (
            isinstance(category_feature, Integral)
            and not isinstance(category_feature, bool)
            and -X.shape[1] <= category_feature < X.shape[1]
        ):
            column = category_feature % X.shape[1]
        else:
            raise ValueError("category_feature must be a valid column index or name.")
        if X.shape[1] < 2:
            raise ValueError(
                "Supply at least one numeric predictor and a category column."
            )
        self.category_map_, self.grouping_report_ = self._group(
            np.delete(X, column, axis=1), y, X[:, column]
        )
        self.category_feature_ = column
        return self

    def transform(self, X):
        """Apply the fitted category map without using outcomes."""
        check_is_fitted(self, ["category_map_", "category_feature_"])
        X = validate_data(self, X, reset=False, dtype=object, ensure_all_finite=False)
        column = self.category_feature_
        categories = X[:, column]
        groups = [self.category_map_.get(label) for label in categories]
        if self.handle_unknown == "error":
            for label, group in zip(categories, groups):
                if group is None:
                    raise ValueError(f"Unknown category {label!r}.")
        codes = [self.unknown_value if group is None else group for group in groups]
        if self.keep_original:
            return np.column_stack((X, codes))
        result = X.copy()
        result[:, column] = codes
        return result.astype(float)

    def category_table(self):
        """Return one row per fitted category with its group and training count."""
        check_is_fitted(self, ["category_map_", "grouping_report_"])
        return [
            {
                "category": category,
                "group": self.category_map_[category],
                "count": count,
            }
            for category, count in self.grouping_report_["category_counts"].items()
        ]

    def merge_table(self):
        """Return one row per merge in the evaluated greedy path."""
        check_is_fitted(self, ["grouping_report_"])
        return [
            dict(step=index, **deepcopy(merge))
            for index, merge in enumerate(self.grouping_report_["merges"], start=1)
        ]

    def get_feature_names_out(self, input_features=None):
        """Return the input names and, if appended, the name of the group column."""
        names = super().get_feature_names_out(input_features)
        if self.keep_original:
            name = names[self.category_feature_]
            group_name = f"{name}_group"
            while group_name in names:
                group_name += "_"
            return np.append(names, group_name)
        return names


class GaussianCategoryGrouper(_CategoryGrouper):
    """Group categories by full equations, slopes, or intercepts.

    Select the nominal column by index or DataFrame column name with
    category_feature. The remaining columns are numeric predictors. Use mode,
    n_groups, and anchor as in group_categories. If n_groups is omitted,
    Gaussian BIC selects a partition. After fit, grouping_report_ records
    category counts, the selected groups and the merge path.

    By default transform replaces the category column with numeric group IDs.
    Set keep_original=True to append the group column and retain the original
    category for category-specific effects. Unseen categories raise by default.
    Set handle_unknown="use_encoded_value" to emit unknown_value (default -1).
    """

    def __init__(
        self,
        *,
        category_feature=-1,
        mode="full",
        n_groups=None,
        anchor=None,
        handle_unknown="error",
        unknown_value=-1,
        keep_original=False,
    ):
        self.category_feature = category_feature
        self.mode = mode
        self.n_groups = n_groups
        self.anchor = anchor
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.keep_original = keep_original

    def _group(self, x, y, categories):
        return group_categories(
            x,
            y,
            categories,
            mode=self.mode,
            n_groups=self.n_groups,
            anchor=self.anchor,
            return_report=True,
        )


class ResponseProfileGrouper(_CategoryGrouper):
    """Group categories using outcome profiles in common predictor cells.

    Select the nominal column by index or DataFrame column name with
    category_feature. The remaining columns are numeric predictors. The group
    count, task, profile mode and cell controls match group_response_profiles.
    The default task="auto" infers regression or binary classification from
    y and records it as task_. For classification, classes_ records the
    two target labels in sorted order.
    Set on_overlap="keep" to fit with the last reachable partition if overlap
    blocks further merges. After fit, grouping_report_ records counts,
    selected groups, merge costs and overlap diagnostics.

    By default transform replaces the category column with numeric group IDs.
    Set keep_original=True to append the group column. Unseen categories raise
    by default. Set handle_unknown="use_encoded_value" to emit unknown_value
    (default -1).
    """

    # Pickles from earlier releases store kind but have no task parameter.
    task = "auto"

    def __init__(
        self,
        *,
        n_groups,
        category_feature=-1,
        task="auto",
        kind=None,
        mode="full",
        max_cells=16,
        min_leaf_rows=50,
        min_cell_count=5,
        min_shared_cells=2,
        on_overlap="error",
        handle_unknown="error",
        unknown_value=-1,
        keep_original=False,
    ):
        self.n_groups = n_groups
        self.category_feature = category_feature
        self.task = task
        self.kind = kind
        self.mode = mode
        self.max_cells = max_cells
        self.min_leaf_rows = min_leaf_rows
        self.min_cell_count = min_cell_count
        self.min_shared_cells = min_shared_cells
        self.on_overlap = on_overlap
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.keep_original = keep_original

    def fit(self, X, y):
        """Learn the category map and record the selected target task."""
        super().fit(X, y)
        self.task_ = self.grouping_report_["task"]
        classes = self.grouping_report_["classes"]
        if classes is not None:
            self.classes_ = np.asarray(classes)
        elif hasattr(self, "classes_"):
            del self.classes_
        return self

    def _group(self, x, y, categories):
        return group_response_profiles(
            x,
            y,
            categories,
            n_groups=self.n_groups,
            task=self.task,
            kind=self.kind,
            mode=self.mode,
            max_cells=self.max_cells,
            min_leaf_rows=self.min_leaf_rows,
            min_cell_count=self.min_cell_count,
            min_shared_cells=self.min_shared_cells,
            on_overlap=self.on_overlap,
            return_report=True,
        )
