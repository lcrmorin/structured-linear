"""Shared category handling for grouped estimators."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import clone

from .._alignment import _check_order
from ..evaluation import _diagnostics, _labels, _metrics


def _column(feature, names, width, name="group_feature"):
    names = list(names)
    if isinstance(feature, str):
        if names.count(feature) == 1:
            return names.index(feature)
    elif isinstance(feature, Integral) and not isinstance(feature, bool):
        if -width <= feature < width:
            return int(feature % width)
    raise ValueError(f"{name} must be a valid index or unique column name.")


def _split(X, column, *, allow_nan=False):
    predictors = np.delete(X, column, axis=1).astype(float)
    if not allow_nan and not np.isfinite(predictors).all():
        raise ValueError("Numeric predictors must be finite.")
    labels = X[:, column]
    for label in labels:
        if not (
            isinstance(label, (str, Integral))
            or isinstance(label, Real)
            and np.isfinite(label)
        ):
            raise ValueError("Group labels must be strings or finite numbers.")
    return predictors, labels


def _fit_grouper(grouper, X, y, column, task):
    """Fit a fresh map on the training rows, preserving explicit task overrides."""
    if grouper is None:
        return None
    fitted = clone(grouper).set_params(category_feature=column)
    if (
        getattr(fitted, "task", None) == "auto"
        and getattr(fitted, "kind", None) is None
    ):
        fitted.set_params(task=task)
    if hasattr(fitted, "_fit_observed"):
        return fitted._fit_observed(X, y)
    return fitted.fit(X, y)


def _indices(groups):
    by_group = {}
    for i, group in enumerate(groups):
        by_group.setdefault(group, []).append(i)
    return by_group


def _count_entities(rows, mapping, categories, entity_ids):
    """Count distinct entities within groups without retaining identifiers."""
    if categories is None and entity_ids is None:
        return rows
    if categories is None or entity_ids is None:
        raise ValueError("Provide both categories and entity_ids for training counts.")
    _check_order(categories, entity_ids)
    labels = _labels(categories, "categories")
    entities = _labels(entity_ids, "entity_ids")
    if len(labels) != len(entities) or any(c not in mapping for c in labels):
        raise ValueError("Provide one category and one entity ID per training row.")
    routes = _indices(mapping[c] for c in labels)
    for row in rows:
        ids = routes.get(row["group"], [])
        if len(ids) != row["count"]:
            raise ValueError("Category counts must match the fitted training groups.")
        row["n_entities"] = len(set(entities[ids]))
    return rows


def _performance(y, pred, prob, classes, routes, supported, entity_ids=None):
    """Report evaluation outcomes without using them to change group routing."""
    y = np.asarray(y)
    if y.shape != (len(pred),):
        raise ValueError("Provide one outcome per input row.")
    if classes is not None:
        if not np.isin(y, classes).all():
            raise ValueError("Expected labels from the fitted classes_.")
    else:
        y = y.astype(float)
        if not np.isfinite(y).all():
            raise ValueError("A regression target must be finite.")
    if entity_ids is not None:
        entities = _labels(entity_ids, "entity_ids")
        if len(entities) != len(pred):
            raise ValueError("Provide one entity ID per evaluation row.")
    result = []
    for group, rows in routes.items():
        row = dict(group=group, fallback=group not in supported, count=len(rows))
        if entity_ids is not None:
            row["n_entities"] = len(set(entities[rows]))
        if classes is None:
            row.update(_metrics(y[rows], pred[rows], False))
        else:
            events = (y[rows] == classes[1]).astype(int)
            count = int(events.sum())
            row.update(
                accuracy=float(np.mean(pred[rows] == y[rows])),
                events=count,
                non_events=len(rows) - count,
                single_class=count in (0, len(rows)),
                observed=float(events.mean()),
            )
            if prob is not None:
                row.update(_metrics(events, prob[rows], True))
                row.update(_diagnostics(events, prob[rows]))
        result.append(row)
    return result
