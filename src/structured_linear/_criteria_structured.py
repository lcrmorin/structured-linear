"""Fixed training designs for the fusion and sparse model families."""

import numpy as np
from sklearn.utils.validation import validate_data

from ._category_fusion import _FUSION_COLUMNS, _CategoryFusion
from ._criteria_utils import check_size
from ._fused import _FusedScorecard
from ._shared import _DataSharedLasso
from ._validation import _cpu_input


def _segment_inputs(est, X):
    features, codes = est._prediction_inputs(X)
    if np.any(codes < 0) or not np.bincount(codes, minlength=len(est.segments_)).all():
        raise ValueError("Supply the training rows with exactly the fitted segments.")
    return features, codes


def _shared_design(est, X):
    features, codes = _segment_inputs(est, X)
    shared = np.flatnonzero(est.shared_coef_)
    segments, columns = np.nonzero(est.segment_deviations_)
    # Use the deviation coefficients on their original scale. The positive
    # deviation weight changes neither the active span nor the L1 curvature.
    width = 1 + len(shared) + len(columns)
    check_size(len(features), width)
    design = np.ones((len(features), width))
    design[:, 1 : 1 + len(shared)] = features[:, shared]
    for j, (segment, column) in enumerate(
        zip(segments, columns), start=1 + len(shared)
    ):
        np.multiply(features[:, column], codes == segment, out=design[:, j])
    return design


def _scorecard_design(est, X):
    values = validate_data(est, _cpu_input(X), reset=False, dtype=float)
    # The first bin is the reference. Only adjacent differences matter,
    # even if two non-adjacent bins happen to have identical scores.
    boundaries = [np.flatnonzero(np.diff(scores)) for scores in est.bin_scores_]
    width = 1 + sum(map(len, boundaries))
    check_size(len(values), width)
    design = np.ones((len(values), width))
    start = 1
    for codes, cuts in zip(est._encode(values), boundaries):
        design[:, start : start + len(cuts)] = codes[:, None] > cuts
        start += len(cuts)
    return design


def _fusion_penalty(est, n, width, mask, warnings):
    """Hessian of the sum-loss fusion penalty on a fixed partition."""
    beta = np.column_stack((est.intercept_, est.coef_))[:, mask]
    labels = est.cluster_labels_
    counts = np.bincount(labels)
    q = beta.shape[1]
    centers = np.zeros((len(counts), q))
    np.add.at(centers, labels, beta)
    centers /= counts[:, None]

    # fusion_tol is a reporting threshold. It may have combined coefficients
    # that the optimizer never made equal, especially via transitive closure.
    noise = 10 * est.tol * (1 + np.max(np.abs(beta)))
    if np.max(np.abs(beta - centers[labels])) > noise:
        warnings.append(
            "Fused labels combine unequal fitted coefficients. EDF unavailable."
        )
        return None

    penalty = np.zeros((width, width))
    # Scalar fusion is locally linear between its knots.
    if q == 1 and np.all(np.diff(np.sort(centers[:, 0])) > noise):
        return penalty

    identity = np.eye(q)
    for i, center in enumerate(centers):
        a = slice(i * q, (i + 1) * q)
        for j in range(i):
            b = slice(j * q, (j + 1) * q)
            diff = center - centers[j]
            distance = np.linalg.norm(diff)
            if distance <= noise:
                warnings.append(
                    "Between-cluster differences are too small for stable EDF."
                )
                return None
            unit = diff / distance
            # Every pair of original segments across the two clusters
            # contributes one Euclidean norm. The solver uses mean loss.
            scale = n * est.alpha * counts[i] * counts[j] / distance
            block = scale * (identity - np.outer(unit, unit))
            penalty[a, a] += block
            penalty[b, b] += block
            penalty[a, b] -= block
            penalty[b, a] -= block
    return penalty


def _fusion_design(est, X, fitted):
    features, codes = _segment_inputs(est, X)
    n = len(features)
    mask = np.zeros(features.shape[1] + 1, dtype=bool)
    mask[_FUSION_COLUMNS[est.fusion_mode]] = True
    q = int(mask.sum())
    r = len(mask) - q
    offset = est.n_clusters_ * q
    width = offset + len(est.segments_) * r
    check_size(n, width)
    base = np.column_stack((np.ones(n), features))
    design = np.zeros((n, width))
    rows = np.arange(n)[:, None]
    clusters = est.cluster_labels_[codes]
    design[rows, clusters[:, None] * q + np.arange(q)] = base[:, mask]
    if r:
        # Coefficients outside the penalty remain specific to each category.
        design[rows, offset + codes[:, None] * r + np.arange(r)] = base[:, ~mask]
    warnings = ["Conditional on the fitted partition defined by fusion_tol."]
    penalty = _fusion_penalty(est, n, width, mask, warnings) if fitted else None
    return design, penalty, width, warnings


def structured_design(est, X, *, fitted=False):
    """Return design, sum-loss penalty curvature, active width and caveats."""
    if isinstance(est, _CategoryFusion):
        return _fusion_design(est, X, fitted)
    if isinstance(est, _DataSharedLasso):
        design = _shared_design(est, X)
        warnings = ["Conditional on the selected shared and deviation coefficients."]
    elif isinstance(est, _FusedScorecard):
        design = _scorecard_design(est, X)
        warnings = ["Conditional on the selected adjacent bin boundaries."]
    else:
        raise TypeError("Expected CategoryFusion, DataSharedLasso or FusedScorecard.")
    # L1 penalties have zero curvature within a fixed active set.
    width = design.shape[1]
    return design, np.zeros((width, width)) if fitted else None, width, warnings
