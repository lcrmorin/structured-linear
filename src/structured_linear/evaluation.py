"""Diagnostics for fixed predictions on common evaluation rows."""

from collections import Counter
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.utils import check_random_state

from ._alignment import _check_order
from .groupers._stability import _bootstrap_samples
from .groupers._validation import validate_positive_integer


def _labels(values, name, *, allow_none=False):
    v = np.asarray(values, dtype=object)
    if (
        v.ndim != 1
        or not v.size
        or any(
            not (
                (allow_none and x is None)
                or isinstance(x, (str, Integral))
                or isinstance(x, Real)
                and np.isfinite(x)
            )
            for x in v
        )
    ):
        raise ValueError(
            f"{name} must be a nonempty vector of strings or finite numbers."
        )
    return v


def _events(y, positive_label):
    v = _labels(y, "y_true")
    _labels([positive_label], "positive_label")
    classes = set(v)
    if len(classes | {positive_label}) > 2 or (
        len(classes) == 1 and isinstance(v[0], str) != isinstance(positive_label, str)
    ):
        raise ValueError("Use binary labels and specify the positive_label.")
    return (v == positive_label).astype(int)


def _numeric(values, n=None, *, probability=False):
    v = np.asarray(values, dtype=float)
    if (
        v.ndim != 1
        or not v.size
        or (n is not None and len(v) != n)
        or not np.isfinite(v).all()
    ):
        raise ValueError("Supply a finite, nonempty vector with one value per row.")
    if probability and np.any((v < 0) | (v > 1)):
        raise ValueError("Probabilities must be in [0, 1].")
    return v


def _calibration(events, probabilities):
    """Estimate a log-odds offset and, separately, a slope with free intercept."""
    rate = events.mean()
    if rate == 0 or rate == 1:
        return None, None
    eps = np.finfo(float).eps
    x = logit(np.clip(np.asarray(probabilities, dtype=float), eps, 1 - eps))
    offset = brentq(lambda a: expit(x + a).mean() - rate, -100, 100)

    # A constant score, complete separation or quasi-separation has no
    # identifiable finite slope. The fixed-slope offset is still useful.
    pos, neg = x[events == 1], x[events == 0]
    if pos.min() >= neg.max() or neg.min() >= pos.max():
        return offset, None
    scale = x.std()
    z = (x - x.mean()) / scale

    def objective(params):
        eta = params[0] + params[1] * z
        residual = expit(eta) - events
        loss = np.mean(np.logaddexp(0, eta) - events * eta)
        return loss, np.array([residual.mean(), (residual * z).mean()])

    result = minimize(
        objective, [logit(rate), 0.0], jac=True, method="BFGS", options={"gtol": 1e-10}
    )
    if not result.success and np.max(np.abs(result.jac)) > 1e-8:
        return offset, None
    slope = float(result.x[1] / scale)
    return offset, slope if np.isfinite(slope) else None


def _rates(events, p):
    return {
        "count": len(events),
        "events": int(events.sum()),
        "observed": float(events.mean()),
        "mean_predicted": float(p.mean()),
    }


def _diagnostics(events, p):
    intercept, slope = _calibration(events, p)
    return dict(
        _rates(events, p), calibration_intercept=intercept, calibration_slope=slope
    )


def calibration_table(y_true, y_prob, *, n_bins=10, positive_label=1):
    """Summarize binary calibration and return quantile bins with sample counts.

    Supply the probability of positive_label for each row. Tied probabilities
    stay together. The calibration intercept fixes the logit slope at one.
    A separate fit estimates the slope with a free intercept. Undefined
    estimates are None. These diagnostics leave the supplied scores unchanged.
    """
    validate_positive_integer(n_bins, "n_bins")
    _check_order(y_true, y_prob)
    events = _events(y_true, positive_label)
    p = _numeric(y_prob, len(events), probability=True)
    order = np.argsort(p)
    sorted_p = p[order]
    # Choose the closest attainable rank boundary to each target quantile.
    # This keeps tied scores together, including ties at the maximum.
    splits = np.flatnonzero(np.diff(sorted_p)) + 1
    if len(splits) >= n_bins:
        halfway = (splits[:-1] + splits[1:]) / 2
        ranks = np.arange(1, n_bins) * len(p) / n_bins
        splits = np.unique(splits[np.searchsorted(halfway, ranks)])
    bins = []
    for rows in np.split(order, splits):
        bins.append(dict(bin=len(bins) + 1, **_rates(events[rows], p[rows])))
    return dict(_diagnostics(events, p), bins=bins)


def plot_calibration(
    y_true,
    y_prob,
    *,
    n_bins=10,
    positive_label=1,
    ax=None,
    label=None,
    show_counts=True,
):
    """Plot observed rates against mean probabilities and return the axes.

    Pass an existing Matplotlib axis and a label to overlay another model.
    Point annotations give the number of observations per bin.
    """
    bins = calibration_table(
        y_true, y_prob, n_bins=n_bins, positive_label=positive_label
    )["bins"]
    if ax is None:
        try:
            from matplotlib import pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "Install structured-linear[plot] for calibration plots."
            ) from exc
        _, ax = plt.subplots()
    if not any(line.get_gid() == "perfect-calibration" for line in ax.lines):
        ax.axline((0, 0), slope=1, gid="perfect-calibration", ls="--", color="0.6")
    x = [b["mean_predicted"] for b in bins]
    y = [b["observed"] for b in bins]
    (line,) = ax.plot(x, y, marker="o", label=label)
    if show_counts:
        mx, my = ax.margins()
        ax.margins(x=max(0.08, mx), y=max(0.09, my))
        for a, b, row in zip(x, y, bins):
            ax.annotate(
                str(row["count"]),
                (a, b),
                xytext=(3, 5),
                textcoords="offset points",
                color=line.get_color(),
            )
    ax.set(xlabel="Mean predicted probability", ylabel="Observed rate")
    if label is not None:
        ax.legend()
    return ax


def _metrics(y, score, binary):
    if not binary:
        errors = y - score
        return {
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "mae": float(np.mean(abs(errors))),
        }
    return {
        "auc": float(roc_auc_score(y, score)) if y.min() != y.max() else None,
        "log_loss": float(log_loss(y, score, labels=[0, 1])),
        "brier": float(np.mean((y - score) ** 2)),
    }


def _difference(values, baseline):
    return {
        key: None if val is None or baseline[key] is None else val - baseline[key]
        for key, val in values.items()
    }


def _check_ids(row_ids, prediction_ids, models, n):
    if row_ids is None and prediction_ids is None:
        return
    if (
        row_ids is None
        or not isinstance(prediction_ids, Mapping)
        or prediction_ids.keys() != models.keys()
    ):
        raise ValueError("Supply row_ids and prediction_ids for every model together.")
    ids = _labels(row_ids, "row_ids")
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError("Supply one unique ID per evaluation row.")
    for name in models:
        if not np.array_equal(ids, _labels(prediction_ids[name], "prediction_ids")):
            raise ValueError(f"{name!r} must identify the same rows in the same order.")


def compare_models(
    y_true,
    predictions,
    *,
    task="classification",
    positive_label=1,
    row_ids=None,
    prediction_ids=None,
    by=None,
    reference=None,
    n_resamples=0,
    groups=None,
    random_state=None,
    confidence=0.95,
):
    """Compare fixed scores on the same rows, optionally with paired intervals.

    Pass a mapping from names to positive-class probabilities or regression
    predictions. Match by position. Supply row_ids and a matching mapping of
    prediction_ids for explicit identity checks. Pandas indexes are checked
    when present. No rows are silently dropped, reordered or joined.

    Each returned row includes metrics and differences from the reference
    model (default first). For n_resamples > 0, percentile intervals use the
    same bootstrap draws for every model. Supply groups for whole-entity
    resampling. Pass by to report each observed stratum in first-seen
    order, with a group key on each row. Entities are then resampled
    within each stratum. The intervals cover performance differences,
    conditional on the supplied scores. Calibration parameters are point
    estimates only.
    """
    if task not in ("classification", "regression"):
        raise ValueError("Choose task='classification' or task='regression'.")
    if not isinstance(predictions, Mapping) or not predictions:
        raise ValueError("predictions must map model names to score vectors.")
    if reference is None:
        reference = next(iter(predictions))
    if reference not in predictions:
        raise ValueError("reference must be a model name in predictions.")
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, Integral)
        or n_resamples < 0
    ):
        raise ValueError("n_resamples must be a nonnegative integer.")
    if not isinstance(confidence, Real) or not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one.")

    binary = task == "classification"
    _check_order(y_true, *predictions.values(), by, groups)
    y = _events(y_true, positive_label) if binary else _numeric(y_true)
    _check_ids(row_ids, prediction_ids, predictions, len(y))
    scores = {
        name: _numeric(v, len(y), probability=binary) for name, v in predictions.items()
    }
    options = {
        "binary": binary,
        "reference": reference,
        "n_resamples": n_resamples,
        "rng": check_random_state(random_state),
        "confidence": confidence,
    }
    if by is None:
        return _compare_rows(y, scores, groups, **options)

    strata = _labels(by, "by", allow_none=True)
    if len(strata) != len(y):
        raise ValueError("by must have one stratum per evaluation row.")
    if groups is not None:
        groups = np.asarray(groups, dtype=object)
        if groups.shape != y.shape:
            raise ValueError("groups must have one entity label per evaluation row.")
    positions = {}
    for i, key in enumerate(strata):
        positions.setdefault(key, []).append(i)
    result = []
    for key, rows in positions.items():
        subset = {name: p[rows] for name, p in scores.items()}
        entities = None if groups is None else groups[rows]
        for row in _compare_rows(y[rows], subset, entities, **options):
            result.append({"group": key, **row})
    return result


def _compare_rows(
    y, scores, groups, *, binary, reference, n_resamples, rng, confidence
):
    metrics = {name: _metrics(y, p, binary) for name, p in scores.items()}
    draws = {name: {metric: [] for metric in row} for name, row in metrics.items()}
    for indices in _bootstrap_samples(len(y), groups, n_resamples, rng):
        target = y[indices]
        sample = {
            name: _metrics(target, p[indices], binary) for name, p in scores.items()
        }
        for name, row in sample.items():
            for metric, delta in _difference(row, sample[reference]).items():
                if delta is not None:
                    draws[name][metric].append(delta)

    result = []
    tail = (1 - confidence) / 2
    for name, score in scores.items():
        row = dict(
            model=name,
            reference=reference,
            count=len(y),
            **metrics[name],
            differences=_difference(metrics[name], metrics[reference]),
            intervals={},
            valid_resamples={},
            n_resamples=int(n_resamples),
            confidence=float(confidence),
        )
        if binary:
            row.update(_diagnostics(y, score))
        if n_resamples:
            for metric, values in draws[name].items():
                row["valid_resamples"][metric] = len(values)
                row["intervals"][metric] = (
                    tuple(map(float, np.quantile(values, [tail, 1 - tail])))
                    if len(values) >= 2
                    else None
                )
        result.append(row)
    return result


def monitor(
    reference,
    current,
    *,
    reference_scores=None,
    current_scores=None,
    reference_y=None,
    current_y=None,
    positive_label=1,
):
    """Measure shifts between two categorical samples without changing any fit.

    Supply one category per row in each period. A category is unseen when
    absent from the reference. Optional positive-class probabilities and
    outcomes add prediction and calibration changes (current minus reference).
    """

    def period(labels, scores, target):
        _check_order(labels, scores, target)
        counts = Counter(_labels(labels, "categories"))
        result = {"count": len(labels)}
        if scores is not None:
            p = _numeric(scores, len(labels), probability=True)
            result["mean_predicted"] = float(p.mean())
        if target is not None:
            if scores is None:
                raise ValueError("Provide scores for any period with outcomes.")
            y = _events(target, positive_label)
            if len(y) != len(labels):
                raise ValueError("Supply one outcome per row.")
            result.update(_diagnostics(y, p))
        return counts, result

    base, before = period(reference, reference_scores, reference_y)
    new, after = period(current, current_scores, current_y)
    rows = []
    for label in dict.fromkeys([*base, *new]):
        old_share = base[label] / before["count"]
        new_share = new[label] / after["count"]
        rows.append(
            {
                "category": label,
                "reference_count": base[label],
                "current_count": new[label],
                "reference_share": old_share,
                "current_share": new_share,
                "change": new_share - old_share,
                "unseen": label not in base,
            }
        )
    unseen = sum(new[label] for label in new if label not in base)
    return {
        "reference": before,
        "current": after,
        "categories": rows,
        "changes": _difference({k: v for k, v in after.items() if k in before}, before),
        "total_variation": 0.5 * sum(abs(row["change"]) for row in rows),
        "unseen_count": unseen,
        "unseen_rate": unseen / after["count"],
    }
