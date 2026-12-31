"""Training support, evaluation and map stability for categorical Pliable."""

import warnings
from collections import Counter

import numpy as np
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from sklearn.utils import _safe_indexing, check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from .._alignment import _check_order
from .._validation import _normalized_weights
from ..groupers._stability import _bootstrap_samples
from ..groupers._validation import validate_positive_integer
from ._routing import _column, _count_entities, _indices, _performance


def training_support(raw, codes, target):
    """Keep sufficient statistics by category, without retaining training rows."""
    shape = (codes.max() + 1, raw.shape[1])
    missing = np.zeros(shape, dtype=np.int64)
    low = np.full(shape, np.inf)
    high = np.full(shape, -np.inf)
    np.add.at(missing, codes, np.isnan(raw))
    np.fmin.at(low, codes, raw)
    np.fmax.at(high, codes, raw)
    return np.bincount(codes, weights=target), missing, low, high


def _partition(model, by):
    """Resolve original column names and indices into category-to-group keys."""
    if by is None:
        return model.category_map_
    features = list(by) if isinstance(by, (tuple, list)) else [by]
    if not features:
        raise ValueError("by must specify at least one column.")
    names = getattr(model, "feature_names_in_", ())
    columns = []
    for feature in features:
        if isinstance(feature, str) and feature == "category" and feature not in names:
            pos = model.category_feature_
        else:
            pos = _column(feature, names, model.n_features_in_, name="by")
        if pos in columns:
            raise ValueError("by must specify distinct columns.")
        columns.append(pos)
    if model.category_feature_ in columns:
        if len(columns) > 1:
            raise ValueError("Select the category column on its own.")
        return {label: label for label in model.categories_}
    if not hasattr(model, "slope_maps_"):
        return model.category_map_
    maps = [
        model.slope_maps_[model._keys[pos - int(pos > model.category_feature_)]]
        for pos in columns
    ]
    if len(maps) == 1:
        return maps[0]
    return {c: tuple(m[c] for m in maps) for c in model.categories_}


def _partition_codes(mapping, labels):
    # Number each distinct key locally, including tuples of crossed groups.
    codes = {}
    return np.array([codes.setdefault(mapping[c], len(codes)) for c in labels])


class _GroupDiagnostics:
    """Inspect one partition at a time, independently of the model's offsets."""

    def group_table(self, *, by=None, categories=None, entity_ids=None):
        """Return group membership, support and predictor ranges on training rows.

        Use a predictor name or index for one slope map, a list for crossed
        maps, or the category column for original labels. The default uses
        category_map_. Each positive-weight row contributes once. Pass the
        categories and entity_ids of these rows to count distinct entities.
        """
        check_is_fitted(self, "_support")
        mapping = _partition(self, by)
        sums, missing, low, high = self._support
        binary = self.task_ == "classification"
        result = []
        for group, ids in _indices(mapping[c] for c in self.categories_).items():
            count = int(self.category_counts_[ids].sum())
            total = sums[ids].sum()
            miss = missing[ids].sum(axis=0)
            lower = low[ids].min(axis=0)
            upper = high[ids].max(axis=0)
            features = {
                key: {
                    "missing": int(miss[j]),
                    "min": float(lower[j]) if miss[j] < count else None,
                    "max": float(upper[j]) if miss[j] < count else None,
                }
                for j, key in enumerate(self._keys)
            }
            result.append(
                {
                    "group": group,
                    "fallback": False,
                    "categories": self.categories_[ids].tolist(),
                    "count": count,
                    "events": int(total) if binary else None,
                    "non_events": count - int(total) if binary else None,
                    "observed": float(total / count),
                    "single_class": bool(total in (0, count)) if binary else None,
                    "features": features,
                }
            )
        return _count_entities(result, mapping, categories, entity_ids)

    def performance_table(self, X, y, *, by=None, entity_ids=None):
        """Evaluate supplied outcomes under a fitted partition, without refitting.

        The by argument selects groups as in group_table. Unknown categories
        using the common equation appear together under group=None.
        """
        _check_order(X, y, entity_ids)
        scores = self.predict_contributions(X).sum(axis=1)
        mapping = _partition(self, by)
        labels = np.asarray(X, dtype=object)[:, self.category_feature_]
        routes = _indices(mapping.get(label) for label in labels)
        classes = getattr(self, "classes_", None)
        if classes is None:
            pred, prob = scores, None
        else:
            pred, prob = classes[(scores > 0).astype(int)], expit(scores)
        y = np.asarray(y)
        result = _performance(
            y, pred, prob, classes, routes, set(mapping.values()), entity_ids
        )
        for row in result:
            ids = routes[row["group"]]
            row["categories"] = list(dict.fromkeys(labels[ids]))
        return result

    def stability_report(
        self,
        X,
        y,
        *,
        by=None,
        n_resamples=100,
        random_state=None,
        groups=None,
        sample_weight=None,
    ):
        """Bootstrap full refits from raw training rows and compare co-membership.

        By default return a dictionary of reports keyed by predictor. Use by
        to request one report for a variable or a combination of variables.
        Supply groups to resample entities and sample_weight as used at fit.

        Indexed inputs must share unique, nonmissing row IDs in the same
        order. Repeated entity IDs belong in the values of groups.
        """
        check_is_fitted(self, "category_map_")
        _check_order(X, y, groups, sample_weight)
        validate_positive_integer(n_resamples, "n_resamples")
        rng = check_random_state(random_state)
        values, y = validate_data(
            self, X, y, reset=False, dtype=object, ensure_all_finite="allow-nan"
        )
        weights = _normalized_weights(sample_weight, len(values))
        keep = np.flatnonzero(weights > 0)
        counts = dict(zip(self.categories_, self.category_counts_))
        if Counter(values[keep, self.category_feature_]) != counts:
            raise ValueError("Supply the original training rows and sample weights.")
        if groups is not None:
            groups = np.asarray(groups, dtype=object)
            if groups.shape != (len(y),):
                raise ValueError("groups must have one entity label per training row.")
            groups = groups[keep]

        # A draw refits all variables once, even when comparing several maps.
        keys = self._keys if by is None else [tuple(by) if isinstance(by, list) else by]
        labels = self.categories_.tolist()
        reference = {k: _partition_codes(_partition(self, k), labels) for k in keys}
        joint = np.zeros((len(labels), len(labels)), dtype=np.int64)
        together = {k: np.zeros_like(joint) for k in keys}
        samples = {k: [] for k in keys}
        failed = 0
        for draw in _bootstrap_samples(len(keep), groups, n_resamples, rng):
            rows = keep[draw]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    fitted = clone(self).fit(
                        _safe_indexing(X, rows),
                        y[rows],
                        sample_weight=None if sample_weight is None else weights[rows],
                    )
            except (
                ValueError,
                np.linalg.LinAlgError,
                FloatingPointError,
                ConvergenceWarning,
            ) as exc:
                failed += 1
                for records in samples.values():
                    records.append(
                        {
                            "error": str(exc),
                            "selected_group_count": None,
                            "group_sizes": None,
                            "adjusted_rand_score": None,
                        }
                    )
                continue

            present = fitted.categories_
            ids = [self._lookup[c] for c in present]
            pairs = np.ix_(ids, ids)
            joint[pairs] += 1
            for key in keys:
                codes = _partition_codes(_partition(fitted, key), present)
                together[key][pairs] += np.equal.outer(codes, codes)
                score = (
                    float(adjusted_rand_score(reference[key][ids], codes))
                    if len(ids) >= 2
                    else None
                )
                sizes = np.bincount(codes, weights=fitted.category_counts_)
                samples[key].append(
                    {
                        "error": None,
                        "selected_group_count": len(sizes),
                        "group_sizes": sizes.astype(int).tolist(),
                        "adjusted_rand_score": score,
                    }
                )

        reports = {
            key: {
                "categories": labels.copy(),
                "co_membership": np.divide(
                    totals, joint, where=joint > 0, out=np.full(joint.shape, np.nan)
                ),
                "co_membership_counts": totals,
                "joint_counts": joint.copy(),
                "n_resamples": int(n_resamples),
                "n_failed": failed,
                "n_successful": int(n_resamples) - failed,
                "resamples": samples[key],
            }
            for key, totals in together.items()
        }
        return reports if by is None else reports[keys[0]]
