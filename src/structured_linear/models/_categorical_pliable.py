"""Matrix-free Pliable fitting for one nominal effect modifier."""

from copy import copy
from numbers import Real

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted, check_scalar, validate_data

from .._model_tools import _PenaltyTools, _record_training
from .._solver import (
    InteractionDesign,
    LogisticInteractionDesign,
    record_convergence,
    solve,
)
from .._validation import _binary_target, _normalized_weights, _validate_solver_controls
from ..groupers._transformers import GaussianCategoryGrouper
from ._effects import _EffectInspection, expand, fit_bases
from ._group_diagnostics import _GroupDiagnostics, training_support
from ._routing import _column, _fit_grouper, _split
from ._slope_groups import fit_slope_groups


class _NominalDesign(InteractionDesign):
    """Use categorical indices for the main and interaction terms independently.

    All groups get a modifier column, with no privileged reference category.
    Centering projects out the common intercept. A one-group modifier is
    dropped because its interaction would duplicate every predictor.
    """

    def __init__(self, x, weight, groups, levels, intercept_penalty):
        self.xp = np
        self.device = None
        self.x, self.weight = x, weight
        self.groups, self.levels = groups, levels
        self.p = x.shape[1]
        # Pad shorter rows with inactive coordinates. The zero start, zero
        # gradient and row-wise shrinkage keep all such entries exactly zero.
        self.k = max((int(g.max()) + 1 for g in groups.values()), default=0)
        self.n_main = 0 if levels is None else int(levels.max()) + 1
        self.intercept_penalty = intercept_penalty
        self.size = self.p + self.n_main + self.p * self.k
        self.mean = np.zeros(self.size)
        self.mean = self.rmatvec(weight)

    def unpack(self, v):
        start = self.p + self.n_main
        return v[: self.p], v[self.p : start], v[start:].reshape(self.p, self.k)

    def matvec(self, v):
        beta, gamma, theta = self.unpack(v)
        score = self.x @ beta
        if self.n_main:
            score += gamma[self.levels]
        for j, codes in self.groups.items():
            score += self.x[:, j] * theta[j, codes]
        return score - self.mean @ v

    def rmatvec(self, residual):
        gradient = np.empty(self.size)
        beta, gamma, theta = self.unpack(gradient)
        beta[:] = self.x.T @ residual
        if self.n_main:
            gamma[:] = np.bincount(self.levels, weights=residual)
        theta.fill(0)
        for j, codes in self.groups.items():
            theta[j] = np.bincount(codes, weights=self.x[:, j] * residual, minlength=self.k)
        return gradient - self.mean * residual.sum()


def _spline_grouper_inputs(grouper, x, keys, splines, blocks):
    # A missing flag with no training variation makes every Gaussian
    # equation rank deficient. Keep the full basis for scoring.
    if isinstance(grouper, GaussianCategoryGrouper):
        flags = [block.stop for key, block in zip(keys, blocks) if key in splines]
        unused = [j for j in flags if not np.any(x[:, j])]
        if unused:
            anchor = np.asarray(grouper.anchor)
            if anchor.shape == (x.shape[1],):
                if np.any(anchor[unused] != 0):
                    raise ValueError("An unused missing indicator needs a zero anchor.")
                grouper = copy(grouper).set_params(anchor=np.delete(anchor, unused))
            x = np.delete(x, unused, axis=1)
    return grouper, x


class _CategoricalPliable(_EffectInspection, _GroupDiagnostics, _PenaltyTools, BaseEstimator):
    """Fit shared coefficients with group-specific Pliable slope adjustments."""

    def __init__(
        self,
        *,
        category_feature,
        grouper=None,
        slope_groups=None,
        splines=None,
        intercepts="group",
        handle_unknown="error",
        intercept_penalty=0.0,
        alpha=1.0,
        l1_ratio=0.5,
        max_iter=10000,
        tol=1e-6,
    ):
        self.category_feature = category_feature
        self.grouper = grouper
        self.slope_groups = slope_groups
        self.splines = splines
        self.intercepts = intercepts
        self.handle_unknown = handle_unknown
        self.intercept_penalty = intercept_penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        tags.input_tags.allow_nan = self.splines is not None
        if tags.classifier_tags is not None:
            tags.classifier_tags.multi_class = False
        return tags

    @_record_training
    def fit(self, X, y, sample_weight=None):
        """Learn the map and estimate the equations on this training fold."""
        if self.intercepts not in ("group", "category", "shared"):
            raise ValueError("intercepts must be 'group', 'category' or 'shared'.")
        if self.handle_unknown not in ("error", "shared"):
            raise ValueError("handle_unknown must be 'error' or 'shared'.")
        for name in ("alpha", "l1_ratio", "intercept_penalty"):
            value = getattr(self, name)
            check_scalar(
                value, name, Real, min_val=0, max_val=1 if name == "l1_ratio" else None
            )
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        _validate_solver_controls(self.max_iter, self.tol)
        schema = copy(self)
        X, y = validate_data(
            schema, X, y, dtype=object, ensure_min_features=2,
            ensure_all_finite="allow-nan" if self.splines is not None else True,
        )
        names = getattr(schema, "feature_names_in_", ())
        column = _column(
            self.category_feature, names, X.shape[1], name="category_feature"
        )
        weight = _normalized_weights(sample_weight, len(X))
        keep = weight > 0
        X, y, weight = X[keep], y[keep], weight[keep]
        raw, labels = _split(X, column, allow_nan=self.splines is not None)
        keys, splines, blocks = fit_bases(self.splines, raw, names, column)
        x = expand(raw, keys, splines) if self.splines is not None else raw
        classification = isinstance(self, ClassifierMixin)
        task = "classification" if classification else "regression"
        if classification:
            classes, target = _binary_target(y)
        else:
            target = np.asarray(y, dtype=float)
            if not np.isfinite(target).all():
                raise ValueError("Regression targets must be finite.")

        if self.slope_groups is not None and self.grouper is not None:
            raise ValueError("Choose either slope_groups or grouper.")
        # Groupers use unweighted rows. Never expose zero-weight labels to them.
        group_input = X
        template = self.grouper
        if splines and template is not None:
            template, expanded = _spline_grouper_inputs(template, x, keys, splines, blocks)
            group_input = np.insert(expanded.astype(object), column, labels, axis=1)
        grouper = _fit_grouper(template, group_input, y, column, task)
        lookup = {}
        codes = np.array([lookup.setdefault(c, len(lookup)) for c in labels])
        mapping = dict(lookup if grouper is None else grouper.category_map_)
        group_by_category = np.array([mapping[label] for label in lookup])
        groups = group_by_category[codes]
        if not np.array_equal(np.unique(groups), np.arange(len(set(mapping.values())))):
            raise ValueError(
                "Grouper must return contiguous group IDs starting at zero."
            )
        levels = {"shared": None, "group": groups, "category": codes}[self.intercepts]
        if levels is not None and not levels.max():
            levels = None
        if classification and levels is not None and self.intercept_penalty == 0:
            events = np.bincount(levels, weights=target)
            if np.any((events == 0) | (events == np.bincount(levels))):
                raise ValueError(
                    "A free intercept has only one class. Set intercept_penalty > 0, "
                    "merge these levels or use intercepts='shared'."
                )

        maps, reports = None, None
        if self.slope_groups is None:
            varying = (j for block in blocks for j in block)
            routes = dict.fromkeys(varying, group_by_category) if groups.max() else {}
            indices = dict.fromkeys(routes, groups)
        else:
            maps, reports = fit_slope_groups(
                self.slope_groups, x, target, list(lookup), codes, task, names, column, blocks
            )
            routes, indices = {}, {}
            for key, block in zip(keys, blocks):
                if key in reports:
                    route = np.array([maps[key][c] for c in lookup])
                    # All columns of this basis reuse one observation index array.
                    routes.update(dict.fromkeys(block, route))
                    indices.update(dict.fromkeys(block, route[codes]))
        design = _NominalDesign(x, weight, indices, levels, self.intercept_penalty)
        initial = None
        solver_design = design
        offset = weight @ target
        if classification:
            solver_design = LogisticInteractionDesign(design, True)
            initial = np.zeros(solver_design.size)
            initial[-1] = np.log(weight[target == 1].sum()) - np.log(
                weight[target == 0].sum()
            )
            offset = 0.0
        result = solve(
            solver_design,
            target - offset,
            self.alpha,
            self.l1_ratio,
            self.max_iter,
            self.tol,
            initial,
        )
        v = result.coefficients[: design.size]
        if classification:
            offset = result.coefficients[-1]
        beta, gamma, theta = design.unpack(v)
        intercept = float(offset - design.mean @ v)

        self.n_features_in_ = schema.n_features_in_
        if len(names):
            self.feature_names_in_ = names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        if classification:
            self.classes_ = classes
        self.task_ = task
        self.category_feature_ = column
        self.splines_ = splines
        self._keys, self._blocks = keys, blocks
        self.category_map_ = mapping
        if maps is None:
            self.__dict__.pop("slope_maps_", None)
            self.__dict__.pop("slope_reports_", None)
        else:
            self.slope_maps_, self.slope_reports_ = maps, reports
        self.grouper_ = grouper
        self.categories_ = np.asarray(list(lookup), dtype=object)
        self._lookup = lookup
        self.predictor_indices_ = np.delete(np.arange(X.shape[1]), column)
        self.intercept_ = intercept
        self.coef_ = beta.copy()
        self.interaction_coef_ = theta.copy()
        self.category_intercepts_ = np.full(len(lookup), intercept)
        if design.n_main:
            self.category_intercepts_ += gamma[
                group_by_category
                if self.intercepts == "group"
                else np.arange(len(lookup))
            ]
        self.category_coef_ = np.tile(beta, (len(lookup), 1))
        for j, route in routes.items():
            self.category_coef_[:, j] += theta[j, route]
        self.category_counts_ = np.bincount(codes)
        self._support = training_support(raw, codes, target)
        record_convergence(self, result)
        return self

    def effect_table(self):
        """Return category equations with basis terms and flags in numeric input order."""
        check_is_fitted(self, "category_map_")
        rows = [
            {
                "category": c,
                "group": self.category_map_[c],
                "count": int(self.category_counts_[i]),
                "intercept": float(self.category_intercepts_[i]),
                "slopes": self.category_coef_[i].tolist(),
            }
            for i, c in enumerate(self.categories_)
        ]

        if getattr(self, "splines_", None):
            terms = self._term_names()
            for row in rows:
                row["terms"] = terms.copy()
        if hasattr(self, "slope_maps_"):
            for row in rows:
                groups = []
                for key, mapping in self.slope_maps_.items():
                    spline = getattr(self, "splines_", {}).get(key)
                    count = 1 if spline is None else spline.n_features_out_ - 1
                    groups.extend([mapping[row["category"]]] * count)
                    if spline is not None:
                        groups.append(0)
                row["slope_groups"] = groups
        return rows

    def predict_contributions(self, X):
        """Return the common intercept followed by one contribution per input."""
        check_is_fitted(self, "category_map_")
        splines = getattr(self, "splines_", {})
        X = validate_data(
            self, X, reset=False, dtype=object,
            ensure_all_finite="allow-nan" if splines else True,
        )
        x, labels = _split(X, self.category_feature_, allow_nan=bool(splines))
        if splines:
            x = expand(x, self._keys, splines)
        # Extra last row is the shared equation for previously unseen labels.
        indices = np.array([self._lookup.get(c, -1) for c in labels])
        if self.handle_unknown == "error" and np.any(indices < 0):
            raise ValueError(
                f"Unknown category {labels[np.flatnonzero(indices < 0)[0]]!r}."
            )
        intercepts = np.append(self.category_intercepts_, self.intercept_)
        slopes = np.vstack((self.category_coef_, self.coef_))
        result = np.empty((len(x), X.shape[1] + 1))
        result[:, 0] = self.intercept_
        result[:, self.category_feature_ + 1] = intercepts[indices] - self.intercept_
        contributions = x * slopes[indices]
        if splines:
            # Include the trailing missingness effect in the raw variable.
            starts = [block.start for block in self._blocks]
            contributions = np.add.reduceat(contributions, starts, axis=1)
        result[:, self.predictor_indices_ + 1] = contributions
        return result


class _CategoricalRegressor(RegressorMixin, _CategoricalPliable):
    def predict(self, X):
        return self.predict_contributions(X).sum(axis=1)


class _CategoricalClassifier(ClassifierMixin, _CategoricalPliable):
    def decision_function(self, X):
        return self.predict_contributions(X).sum(axis=1)

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1 - p, p))

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]
