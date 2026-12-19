"""Response-profile grouping from category-by-cell summaries."""

from dataclasses import dataclass
import numpy as np
from scipy.special import rel_entr
from sklearn.utils.multiclass import type_of_target

from .._target import infer_task, validate_task

from ._cells import JointCells, tables
from ._report import grouping_result
from ._validation import (
    grouping_inputs,
    validate_group_count,
    validate_positive_integer,
)


@dataclass
class OffsetProfile:
    h: np.ndarray
    t: np.ndarray
    q: float
    counts: np.ndarray

    @classmethod
    def from_cells(cls, eta, weights, counts):
        eta = np.asarray(eta, dtype=float)
        w = np.asarray(weights, dtype=float)
        if w.sum() <= 0:
            raise ValueError("An offset profile needs observed cells.")
        eta = eta - eta[np.flatnonzero(w)[0]]
        h = np.diag(w) - np.outer(w, w) / w.sum()
        return cls(h, h @ eta, float(eta @ h @ eta), np.asarray(counts, dtype=float))

    def union(self, other):
        return OffsetProfile(
            self.h + other.h,
            self.t + other.t,
            self.q + other.q,
            self.counts + other.counts,
        )

    def cost(self):
        # The constant-vector null direction is intentional; no ridge alters it.
        solution = np.linalg.pinv(self.h, rcond=1e-12, hermitian=True) @ self.t
        return float(self.q - self.t @ solution)


@dataclass
class ConditionalProfile:
    mass: np.ndarray
    total: np.ndarray
    counts: np.ndarray
    kind: str

    def union(self, other):
        if self.kind != other.kind:
            raise ValueError("Cannot combine different losses.")
        return ConditionalProfile(
            self.mass + other.mass,
            self.total + other.total,
            self.counts + other.counts,
            self.kind,
        )


def pliable_cost(a, b):
    return a.union(b).cost() - a.cost() - b.cost()


def segmentation_cost(a, b):
    if a.kind != b.kind:
        raise ValueError("Cannot combine different losses.")
    overlap = (a.mass > 0) & (b.mass > 0)
    na, nb = a.mass[overlap], b.mass[overlap]
    ma, mb = a.total[overlap] / na, b.total[overlap] / nb
    if a.kind == "regression":
        return float(np.sum((na / (na + nb)) * nb * (ma - mb) ** 2))
    if a.kind == "classification":
        pooled = (a.total[overlap] + b.total[overlap]) / (na + nb)
        kl = lambda p: rel_entr(p, pooled) + rel_entr(1 - p, 1 - pooled)
        return float(np.sum(na * kl(ma) + nb * kl(mb)))
    raise ValueError("Unknown loss kind.")


def _cell_profile(counts, totals, kind, offset):
    """Add Jeffreys half-counts once per observed binary category cell."""
    n = np.asarray(counts, dtype=float)
    s = np.asarray(totals, dtype=float)
    observed = n > 0
    mass, total = (
        (n + observed, s + 0.5 * observed) if kind == "classification" else (n, s)
    )
    if not offset:
        return ConditionalProfile(mass, total, n, kind)
    if kind == "regression":
        eta = np.divide(s, n, out=np.zeros_like(s), where=observed)
        return OffsetProfile.from_cells(eta, n, n)
    probability = np.divide(total, mass, out=np.full_like(s, 0.5), where=observed)
    eta = np.log(probability) - np.log1p(-probability)
    return OffsetProfile.from_cells(eta, mass * probability * (1 - probability), n)


def _profile_partition(profiles, rule, min_cell_count, shared_cells, n_groups):
    active = {(i,): p for i, p in enumerate(profiles)}
    cost = {"pliable": pliable_cost, "segmentation": segmentation_cost}[rule]
    merges = []
    while len(active) > n_groups:
        keys = sorted(active)
        choices = []
        blocked = []
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                overlap = (active[a].counts >= min_cell_count) & (
                    active[b].counts >= min_cell_count
                )
                observed = int(overlap.sum())
                if observed >= shared_cells:
                    choices.append((cost(active[a], active[b]), a, b))
                else:
                    blocked.append((a, b, observed))
        if not choices:
            return keys, merges, blocked
        increment, a, b = min(choices)
        merges.append((a, b, increment))
        merged = tuple(sorted(a + b))
        active[merged] = active.pop(a).union(active.pop(b))
    return sorted(active), merges, []


def _profile_target(y, task, kind):
    validate_task(task)
    if kind is not None:
        legacy_tasks = {"regression": "regression", "binary": "classification"}
        if not isinstance(kind, str) or kind not in legacy_tasks:
            raise ValueError("kind must be 'regression' or 'binary'")
        legacy_task = legacy_tasks[kind]
        if task not in ("auto", legacy_task):
            raise ValueError("task and kind specify different tasks")
        task = legacy_task

    target = np.asarray(y)
    if target.ndim != 1 or not target.size:
        raise ValueError("y must be a nonempty one-dimensional target")
    if task == "auto":
        task = infer_task(target)
    if task == "regression":
        return target, task, None

    # Legacy kind='binary' accepted a single observed 0/1 class.
    if kind == "binary":
        legacy_labels = ["0", "1"] if target.dtype.kind in "US" else [0, 1]
        if np.isin(target, legacy_labels).all():
            return target, task, [0, 1]
    if type_of_target(target) == "binary":
        classes, encoded = np.unique(target, return_inverse=True)
        if len(classes) == 2:
            return encoded, task, classes.tolist()
    raise ValueError("Classification requires exactly two class labels.")


def group_response_profiles(
    x,
    y,
    categories,
    *,
    n_groups,
    task="auto",
    kind=None,
    mode="full",
    max_cells=16,
    min_leaf_rows=50,
    min_cell_count=5,
    min_shared_cells=2,
    on_overlap="error",
    return_report=False,
):
    """Return a map from original labels to group IDs based on response profiles.

    Construct common predictor cells from training features and compare
    category means or event rates using training outcomes. Use mode="full"
    to compare response levels, or mode="offset" to compare profiles with a
    separate additive offset for each category. For binary outcomes, offsets
    act on the logit scale. By default task="auto" infers the task from y.
    Use task="regression" or task="classification" to override inference.
    Classification accepts two class labels. The second sorted class is
    the event. The legacy kind="regression" and kind="binary" aliases remain
    available.

    Request the desired number of groups with n_groups. A merge requires
    min_shared_cells cells with at least min_cell_count rows in each group.
    If the greedy path stops before n_groups, raise ValueError by default.
    Use on_overlap="keep" to return the last reachable partition. Use
    return_report=True to return the map and its grouping report. Missing
    predictors use training medians and missingness indicators. Group IDs
    start at zero and follow first category occurrence.
    """
    if on_overlap not in ("error", "keep"):
        raise ValueError("on_overlap must be 'error' or 'keep'")
    if mode not in ("full", "offset"):
        raise ValueError("mode must be 'full' or 'offset'")
    for name, value in (
        ("max_cells", max_cells),
        ("min_leaf_rows", min_leaf_rows),
        ("min_cell_count", min_cell_count),
        ("min_shared_cells", min_shared_cells),
    ):
        validate_positive_integer(value, name)

    y, task, classes = _profile_target(y, task, kind)
    x, y, labels, codes = grouping_inputs(
        x, y, categories, allow_missing_predictors=True
    )
    validate_group_count(n_groups, len(labels))
    cells = JointCells(max_cells, min_leaf_rows).fit(x)
    counts, totals = tables(
        codes, cells.predict(x), y, len(labels), len(cells.leaf_ids)
    )
    offset_profiles = mode == "offset"
    profiles = [
        _cell_profile(count, total, task, offset_profiles)
        for count, total in zip(counts, totals)
    ]
    partition, merges, blocked = _profile_partition(
        profiles,
        "pliable" if offset_profiles else "segmentation",
        min_cell_count,
        min_shared_cells,
        n_groups,
    )
    if blocked and on_overlap == "error":
        raise ValueError(
            f"Overlap permits only {len(partition)} groups along the merge path"
        )
    cost_metric = {
        ("regression", "full"): "cell_squared_error_increase",
        ("classification", "full"): "cell_log_loss_increase",
        ("regression", "offset"): "offset_adjusted_squared_error_increase",
        (
            "classification",
            "offset",
        ): "offset_adjusted_weighted_logit_squared_error_increase",
    }[task, mode]
    mapping, report = grouping_result(
        labels,
        counts.sum(axis=1),
        partition,
        merges,
        requested_group_count=int(n_groups),
        selection="fixed",
        stop_reason="insufficient_overlap" if blocked else "requested_group_count",
        cost_metric=cost_metric,
        task=task,
        classes=classes,
        overlap=dict(
            cell_count=len(cells.leaf_ids),
            min_cell_count=int(min_cell_count),
            min_shared_cells=int(min_shared_cells),
            blocked_pairs=[
                dict(
                    left=[labels[i] for i in a],
                    right=[labels[i] for i in b],
                    shared_cells=observed,
                )
                for a, b, observed in blocked
            ],
        ),
    )
    return (mapping, report) if return_report else mapping
