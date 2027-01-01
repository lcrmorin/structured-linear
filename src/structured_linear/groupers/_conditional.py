"""Category grouping by distances between regularized pilot equations."""

import warnings
from inspect import signature
from numbers import Real

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from ._gaussian import MODES
from ._profile import _profile_target
from ._report import grouping_result
from ._transformers import _CategoryGrouper
from ._validation import grouping_inputs, validate_group_count

_LOGISTIC_HAS_ALPHA = "alpha" in signature(LogisticRegression).parameters


def _pilot(x, y, task, alpha):
    if task == "classification":
        # scikit-learn 1.10 introduced alpha and deprecated its reciprocal C.
        penalty = {"alpha": alpha} if _LOGISTIC_HAS_ALPHA else {"C": 1 / alpha}
        model = LogisticRegression(**penalty, max_iter=500, tol=1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(x, y)
            except ConvergenceWarning as exc:
                raise ValueError(
                    "A logistic pilot failed to converge. Try increasing alpha."
                ) from exc
        return float(model.intercept_[0]), model.coef_[0]
    model = Ridge(alpha=alpha).fit(x, y)
    return float(model.intercept_), model.coef_


def _pilots(x, y, labels, codes, task, alpha, anchor, on_single_class):
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    at_anchor = (anchor - scaler.mean_) / scaler.scale_
    pooled = None
    records = []
    intercepts = np.empty(len(labels))
    slopes = np.empty((len(labels), x.shape[1]))
    for code, label in enumerate(labels):
        mask = codes == code
        xc, yc = z[mask], y[mask]
        rank = int(np.linalg.matrix_rank(xc - xc.mean(axis=0)))
        events = int(yc.sum()) if task == "classification" else None
        if events in (0, len(yc)):
            if on_single_class == "error":
                raise ValueError(
                    f"Category {label!r} contains a single class. "
                    "Use on_single_class='pooled' to substitute the pooled pilot."
                )
            if pooled is None:
                pooled = _pilot(z, y, task, alpha)
            intercept, slope = pooled
            status = "pooled_single_class"
        else:
            intercept, slope = _pilot(xc, yc, task, alpha)
            status = "estimated" if rank == x.shape[1] else "ridge_rank_deficient"
        intercepts[code] = intercept
        slopes[code] = slope
        records.append(
            dict(
                category=label,
                status=status,
                rank=rank,
                events=events,
                intercept=float(intercept + at_anchor @ slope),
                slopes=(slope / scaler.scale_).tolist(),
            )
        )
    return z, intercepts, slopes, records


def _signatures(z, intercepts, slopes, pilots, mode):
    if mode == "intercepts":
        return np.array([[pilot["intercept"]] for pilot in pilots])

    # The shared R factor preserves distances on the entire training design
    # without storing a predictions matrix of size n_rows x n_categories.
    r = np.linalg.qr(z, mode="r") / np.sqrt(len(z))
    effects = slopes @ r.T
    if mode == "slopes":
        return effects
    return np.column_stack((intercepts, effects))


def _ward(signatures, counts, n_groups, *, allowed=None):
    """Update only distances involving the new centroid. Ties follow input order."""
    groups = {i: (i,) for i in range(len(counts))}
    mass = counts.astype(float)
    merges = []
    if len(groups) == n_groups:
        return list(groups.values()), merges

    # ||s_i - s_j||^2 is the mean squared score difference on the reference.
    costs = cdist(signatures, signatures, metric="sqeuclidean")
    costs *= mass[:, None] * mass / (mass[:, None] + mass)
    if allowed is not None:
        # A merge is admissible only when every cross-pair is allowed.
        if not np.isfinite(costs).all():
            raise ValueError("Non-finite merge cost. Check predictor and target scales.")
        costs[~allowed] = np.inf
    np.fill_diagonal(costs, np.inf)
    while len(groups) > n_groups:
        i, j = np.unravel_index(costs.argmin(), costs.shape)
        if not np.isfinite(costs[i, j]):
            if allowed is not None:
                break
            raise ValueError(
                "Non-finite merge cost. Check predictor and target scales."
            )
        merges.append((groups[i], groups[j], costs[i, j]))
        groups[i] = tuple(sorted(groups[i] + groups.pop(j)))
        mass[i] += mass[j]
        signatures[i] += mass[j] / mass[i] * (signatures[j] - signatures[i])
        costs[j, :] = costs[:, j] = np.inf
        others = [k for k in groups if k != i]
        if others:
            new = cdist(signatures[[i]], signatures[others], metric="sqeuclidean")[0]
            new *= mass[i] * mass[others] / (mass[i] + mass[others])
            if allowed is not None:
                allowed[i, others] &= allowed[j, others]
                allowed[others, i] = allowed[i, others]
                new[~allowed[i, others]] = np.inf
            costs[i, others] = costs[others, i] = new
    return list(groups.values()), merges


def group_conditional_effects(
    x,
    y,
    categories,
    *,
    n_groups,
    task="auto",
    mode="full",
    anchor=None,
    alpha=1.0,
    on_single_class="error",
    return_report=False,
):
    """Learn a group map from linear or binary logistic pilot predictions.

    Standardize finite predictors on the full training sample. Fit one ridge
    or logistic pilot per category with unpenalized intercept and slope
    penalty alpha. Compare predictions on the same training predictors
    for every category, on the logit scale for classification. Mode "full"
    compares complete equations, "slopes" removes each equation's mean score,
    and "intercepts" compares scores only at the common anchor (default zero
    in the original coordinates).

    Ward merges minimize the increase in count-weighted squared dispersion of
    these pilot scores. Pilots stay fixed throughout the merge path. They can
    extrapolate where predictor support differs between categories. Set
    return_report=True for merge costs, category counts and pilot diagnostics.
    """
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("mode must be 'full', 'slopes', or 'intercepts'")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, Real)
        or not (np.isfinite(alpha) and alpha > 0)
    ):
        raise ValueError("alpha must be a positive finite number")
    if on_single_class not in ("error", "pooled"):
        raise ValueError("on_single_class must be 'error' or 'pooled'")
    y, task, classes = _profile_target(y, task, None)
    x, y, labels, codes = grouping_inputs(x, y, categories)
    validate_group_count(n_groups, len(labels))
    anchor = np.zeros(x.shape[1]) if anchor is None else np.asarray(anchor, float)
    if anchor.shape != (x.shape[1],) or not np.isfinite(anchor).all():
        raise ValueError("anchor must contain one finite value per predictor")

    z, intercepts, slopes, pilots = _pilots(
        x, y, labels, codes, task, alpha, anchor, on_single_class
    )
    signatures = _signatures(z, intercepts, slopes, pilots, mode)
    counts = np.bincount(codes)
    partition, merges = _ward(signatures, counts, n_groups)
    mapping, report = grouping_result(
        labels,
        counts,
        partition,
        merges,
        requested_group_count=int(n_groups),
        selection="fixed",
        stop_reason="requested_group_count",
        cost_metric=(
            "weighted_logit_dispersion_increase"
            if task == "classification"
            else "weighted_prediction_dispersion_increase"
        ),
        overlap=None,
        task=task,
        classes=classes,
        mode=mode,
        alpha=float(alpha),
        anchor=anchor.tolist(),
        pilots=pilots,
    )
    return (mapping, report) if return_report else mapping


class ConditionalEffectGrouper(_CategoryGrouper):
    """Merge categories with similar regularized conditional predictions.

    Select the nominal column by position or name with category_feature.
    The remaining predictors must be finite and numeric. Use mode="full"
    for complete equations, "slopes" for mean-centered effects or
    "intercepts" for effects at one anchor. See group_conditional_effects
    for the score metric. n_groups fixes the number of groups.

    The default task="auto" infers binary classification or regression from
    y. Classification fits require both classes in each category by default.
    Set on_single_class="pooled" to use the training-wide pilot for any
    one-class category. Inspect grouping_report_["pilots"] for these
    substitutions and rank-deficient fits, plus coefficients in original
    predictor units and intercepts at the anchor.

    Transform replaces the category with its group ID. Set keep_original=True
    to append that ID instead. Unseen categories raise by default. Set
    handle_unknown="use_encoded_value" to emit unknown_value.
    """

    def __init__(
        self,
        *,
        n_groups,
        category_feature=-1,
        task="auto",
        mode="full",
        anchor=None,
        alpha=1.0,
        on_single_class="error",
        handle_unknown="error",
        unknown_value=-1,
        keep_original=False,
    ):
        self.n_groups = n_groups
        self.category_feature = category_feature
        self.task = task
        self.mode = mode
        self.anchor = anchor
        self.alpha = alpha
        self.on_single_class = on_single_class
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.keep_original = keep_original

    def fit(self, X, y):
        """Learn the map, pilot diagnostics and task on training rows only."""
        super().fit(X, y)
        self.task_ = self.grouping_report_["task"]
        classes = self.grouping_report_["classes"]
        if classes is not None:
            self.classes_ = np.asarray(classes)
        elif hasattr(self, "classes_"):
            del self.classes_
        return self

    def _group(self, x, y, categories):
        return group_conditional_effects(
            x,
            y,
            categories,
            n_groups=self.n_groups,
            task=self.task,
            mode=self.mode,
            anchor=self.anchor,
            alpha=self.alpha,
            on_single_class=self.on_single_class,
            return_report=True,
        )
