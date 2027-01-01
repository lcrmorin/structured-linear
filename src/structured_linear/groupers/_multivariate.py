"""Supervised joint bins for dense numeric predictors."""

from copy import copy
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted, validate_data

from .._alignment import _check_order
from ._profile import _profile_target
from ._validation import validate_positive_integer


def _leaf_paths(tree):
    """Yield the leaves in left-to-right order, independent of node IDs."""
    stack = [(0, ())]
    while stack:
        node, path = stack.pop()
        left, right = tree.children_left[node], tree.children_right[node]
        if left == right:
            yield node, path
        else:
            stack.append((right, path + ((node, ">"),)))
            stack.append((left, path + ((node, "<="),)))


class MultivariateBinner(TransformerMixin, BaseEstimator):
    """Partition two or more numeric predictors into joint, supervised bins.

    A decision tree partitions the rows by Gini impurity for binary labels
    or squared error for regression. Fit inside each training fold. Bin IDs
    identify leaves and have no ordinal meaning. For a linear downstream
    model, use a categorical encoding such as one-hot indicators.

    Parameters
    ----------
    max_bins : int, default=6
        Maximum number of leaves, at least two. The fitted tree can have
        fewer bins, including one if no split is possible.
    min_samples_leaf : int or float, default=0.05
        Minimum row count per child, or a fraction strictly between zero
        and one, rounded up after multiplying by the training row count.
    task : {"auto", "regression", "classification"}, default="auto"
        Infer binary classification for two class labels and regression
        for other numeric responses. Use an explicit task to override.
    random_state : int or None, default=0
        Seed controlling the choice among tied splits.

    Attributes
    ----------
    task_ : str
        Resolved task.
    classes_ : ndarray of shape (2,)
        Sorted labels for classification. The second label is the event.
    n_bins_ : int
        Number of fitted bins.
    tree_ : DecisionTreeClassifier or DecisionTreeRegressor
        Fitted scikit-learn tree.

    Notes
    -----
    Fit and transform require finite dense inputs. As in scikit-learn
    trees, feature values are converted to float32 before comparison
    with the stored double-precision thresholds. A value equal to a
    threshold goes left.
    """

    def __init__(
        self, *, max_bins=6, min_samples_leaf=0.05, task="auto", random_state=0
    ):
        self.max_bins = max_bins
        self.min_samples_leaf = min_samples_leaf
        self.task = task
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        tags.transformer_tags.preserves_dtype = []
        return tags

    def fit(self, X, y):
        """Learn the partition using only the supplied training rows."""
        validate_positive_integer(self.max_bins, "max_bins")
        if self.max_bins < 2:
            raise ValueError("max_bins must be at least two.")
        if (
            isinstance(self.min_samples_leaf, bool)
            or not isinstance(self.min_samples_leaf, Real)
            or not self.min_samples_leaf > 0
        ):
            raise ValueError("min_samples_leaf must be a positive count or fraction.")
        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, Integral)
        ):
            raise ValueError("random_state must be an integer or None.")
        _check_order(X, y)
        # Keep a failed refit from changing the schema of a working tree.
        schema = copy(self)
        # Mixed string/NaN sequences otherwise coerce the missing label to "nan".
        if isinstance(y, (list, tuple)) and np.asarray(y).dtype.kind in "US":
            y = np.asarray(y, dtype=object)
        X, y = validate_data(schema, X, y, dtype=np.float32, ensure_min_features=2)
        names = getattr(schema, "feature_names_in_", None)
        if names is not None and len(set(names)) != len(names):
            raise ValueError("Use unique feature names.")
        _, task, classes = _profile_target(y, self.task, None)
        estimator = DecisionTreeRegressor if classes is None else DecisionTreeClassifier
        fitted = estimator(
            max_leaf_nodes=self.max_bins,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        ).fit(X, y)
        codes = np.full(fitted.tree_.node_count, -1, dtype=np.intp)
        for code, (node, _) in enumerate(_leaf_paths(fitted.tree_)):
            codes[node] = code

        self.tree_ = fitted
        self._leaf_codes = codes
        self.task_ = task
        self.n_bins_ = fitted.get_n_leaves()
        self.n_features_in_ = schema.n_features_in_
        if names is not None:
            self.feature_names_in_ = names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        if classes is not None:
            self.classes_ = fitted.classes_
        elif hasattr(self, "classes_"):
            del self.classes_
        return self

    def transform(self, X):
        """Return one integer column of consecutive bin IDs starting at zero."""
        check_is_fitted(self, "tree_")
        X = validate_data(self, X, reset=False, dtype=np.float32)
        return self._leaf_codes[self.tree_.apply(X), None]

    def get_feature_names_out(self, input_features=None):
        """Return the single output column name, 'bin'."""
        check_is_fitted(self, "tree_")
        if input_features is not None:
            if np.shape(input_features) != (self.n_features_in_,):
                raise ValueError("input_features must have one name per input column.")
            if hasattr(self, "feature_names_in_") and not np.array_equal(
                input_features, self.feature_names_in_
            ):
                raise ValueError("input_features must match feature_names_in_.")
        return np.array(["bin"], dtype=object)

    def bin_table(self):
        """Return one dictionary per bin in transform order.

        Each row contains bin, rule, conditions, training count and fraction,
        plus the event_rate for classes_[1] or the regression mean_target.
        Each condition gives a feature name, zero-based index, operator and
        exact threshold. Apply all conditions along the path after casting
        features to float32. An unsplit tree has an empty list of conditions.
        """
        check_is_fitted(self, "tree_")
        tree = self.tree_.tree_
        names = getattr(self, "feature_names_in_", None)
        statistic = "event_rate" if self.task_ == "classification" else "mean_target"
        rows = []
        for code, (node, path) in enumerate(_leaf_paths(tree)):
            conditions = []
            for split, operator in path:
                index = int(tree.feature[split])
                conditions.append(
                    {
                        "feature": str(names[index])
                        if names is not None
                        else f"x{index}",
                        "index": index,
                        "operator": operator,
                        "threshold": float(tree.threshold[split]),
                    }
                )
            rule = " and ".join(
                f"{c['feature']} {c['operator']} {c['threshold']}" for c in conditions
            )
            count = int(tree.n_node_samples[node])
            rows.append(
                {
                    "bin": code,
                    "rule": rule or "all rows",
                    "conditions": conditions,
                    "count": count,
                    "fraction": count / int(tree.n_node_samples[0]),
                    statistic: float(tree.value[node, 0, -1]),
                }
            )
        return rows
