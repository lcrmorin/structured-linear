"""Basis expansion and inspection on the original predictor scale."""

from collections.abc import Mapping

import numpy as np
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted

from ._routing import _column
from ._spline import Spline


def fit_bases(spec, x, names, column):
    """Return original keys, fitted bases, and the varying columns per input."""
    width = x.shape[1] + 1
    keys = [names[i] if len(names) else i for i in range(width) if i != column]
    fitted = {}
    if spec is not None:
        if not isinstance(spec, Mapping):
            raise TypeError("splines must map numeric predictors to Spline instances.")
        if len(set(keys)) != len(keys):
            raise ValueError("splines requires unique predictor names.")
        for feature, template in spec.items():
            pos = _column(feature, names, width, name="splines predictor")
            if pos == column:
                raise ValueError("splines cannot include the category_feature.")
            j = pos - int(pos > column)
            if keys[j] in fitted:
                raise ValueError("A predictor can occur only once in splines.")
            if not isinstance(template, Spline):
                raise TypeError("Each value in splines must be a Spline instance.")
            fitted[keys[j]] = (
                clone(template).set_output(transform="default").fit(x[:, [j]])
            )

    blocks = []
    start = 0
    for key in keys:
        size = fitted[key].n_features_out_ if key in fitted else 1
        # The final column of a spline is a common missingness effect.
        blocks.append(range(start, start + size - int(key in fitted)))
        start += size
    return keys, fitted, blocks


def expand(x, keys, splines):
    if not splines:
        if not np.isfinite(x).all():
            raise ValueError("Numeric predictors must be finite.")
        return x
    values = np.column_stack(
        [
            splines[key].transform(x[:, [j]]) if key in splines else x[:, j]
            for j, key in enumerate(keys)
        ]
    )
    if not np.isfinite(values).all():
        raise ValueError("Numeric predictors without splines must be finite.")
    return values


def _feature_name(key):
    return key if isinstance(key, str) else f"x{key}"


class _EffectInspection:
    """Inspect an effective equation without exposing the solver parameterization."""

    def _term_names(self):
        names = []
        for key in self._keys:
            name = _feature_name(key)
            if key in self.splines_:
                names.extend(self.splines_[key].get_feature_names_out([name]).tolist())
            else:
                names.append(name)
        return names

    def formula(self, category, *, precision=6):
        """Format one fitted category equation in centered spline and linear terms.

        B(name) is the vector of scaled, median-centered basis values from
        splines_[name], excluding the indicator for a missing measurement.
        For a classifier the left side is the log odds of classes_[1].
        This display rounds coefficients. Use predict for scoring.
        """
        check_is_fitted(self, "category_map_")
        if not isinstance(precision, int) or not 1 <= precision <= 17:
            raise ValueError("precision must be an integer between 1 and 17.")
        index = self._lookup.get(category)
        if index is None:
            if self.handle_unknown == "error":
                raise ValueError(f"Unknown category {category!r}.")
            intercept, slopes = self.intercept_, self.coef_
        else:
            intercept = self.category_intercepts_[index]
            slopes = self.category_coef_[index]
        label = self.category_feature_
        if hasattr(self, "feature_names_in_"):
            label = self.feature_names_in_[label]
        given = f"x, {_feature_name(label)}={category!r}"
        lhs = f"E[y | {given}]"
        if self.task_ == "classification":
            lhs = f"logit P(y={self.classes_.tolist()[1]!r} | {given})"
        terms = [f"{lhs} = {intercept:z.{precision}g}"]
        for key, block in zip(self._keys, self._blocks):
            name = _feature_name(key)
            if key in self.splines_:
                weights = ", ".join(f"{slopes[j]:z.{precision}g}" for j in block)
                terms.append(f"+ dot([{weights}], B({name}))")
                terms.append(f"{slopes[block.stop]:+z.{precision}g} * missing({name})")
            else:
                terms.append(f"{slopes[block.start]:+z.{precision}g} * {name}")
        return "\n  ".join(terms)

    def effect_curve(self, feature, values=None):
        """Return one partial effect per fitted group, in original input units.

        Each record contains group, categories, values and effect. The effect
        excludes the intercept and is measured relative to the spline's
        training median or zero for a linear term. For binary classification
        it is on the log-odds scale. Provide finite values for a linear term.
        """
        check_is_fitted(self, "category_map_")
        pos = _column(
            feature,
            getattr(self, "feature_names_in_", ()),
            self.n_features_in_,
            name="feature",
        )
        if pos == self.category_feature_:
            raise ValueError("Choose a numeric predictor, not the category_feature.")
        j = pos - int(pos > self.category_feature_)
        key, block = self._keys[j], self._blocks[j]
        basis = self.splines_.get(key)
        if values is None:
            if basis is None:
                raise ValueError("Provide values for a linear predictor.")
            values = basis.grid_
        grid = np.asarray(values, dtype=float)
        if grid.ndim != 1 or not grid.size or not np.isfinite(grid).all():
            raise ValueError("values must be a nonempty finite one-dimensional grid.")
        design = (
            grid[:, None] if basis is None else basis.transform(grid[:, None])[:, :-1]
        )
        mapping = (
            self.slope_maps_[key]
            if hasattr(self, "slope_maps_")
            else self.category_map_
        )
        groups = {}
        for label, group in mapping.items():
            groups.setdefault(group, []).append(label)
        rows = []
        for group, labels in sorted(groups.items()):
            w = self.category_coef_[self._lookup[labels[0]], block.start : block.stop]
            rows.append(
                dict(
                    group=group,
                    categories=labels,
                    values=grid.copy(),
                    effect=design @ w,
                )
            )
        return rows

    def plot_effect(
        self, feature, values=None, *, ax=None, group_labels=None, show_support=False
    ):
        """Plot centered effects and return the Matplotlib axes.

        group_labels maps fitted group IDs to legend text for this feature.
        Unspecified groups keep their default labels. Labels only affect
        the display, leaving the fitted map and predictions unchanged.
        show_support adds observed training counts and a range bar for each
        group, restricted to the displayed grid.
        """
        if group_labels is not None and not isinstance(group_labels, Mapping):
            raise TypeError("group_labels must map group IDs to legend labels.")
        rows = self.effect_curve(feature, values)
        if show_support:
            support = {r["group"]: r for r in self.group_table(by=feature)}
            col = _column(feature, getattr(self, "feature_names_in_", ()), self.n_features_in_)
            key = self._keys[col - int(col > self.category_feature_)]
        if ax is None:
            try:
                from matplotlib import pyplot as plt
            except ImportError as exc:
                raise ImportError(
                    "Install structured-linear[plot] to plot fitted effects."
                ) from exc
            _, ax = plt.subplots()
        for i, row in enumerate(rows):
            order = np.argsort(row["values"])
            label = "Shared" if len(rows) == 1 else f"Group {row['group']}"
            if group_labels is not None:
                label = group_labels.get(row["group"], label)
            if show_support:
                group = support[row["group"]]
                stats = group["features"][key]
                n = group["count"] - stats["missing"]
                label = f"{label} (n={n:,})"
            x = row["values"][order]
            line, = ax.plot(x, row["effect"][order], label=label)
            if show_support and n:
                lo, hi = max(x[0], stats["min"]), min(x[-1], stats["max"])
                if lo <= hi:
                    height = 0.025 + i * min(0.035, 0.2 / len(rows))
                    ax.plot(
                        [lo, hi], [height, height], transform=ax.get_xaxis_transform(),
                        color=line.get_color(), marker="|", linewidth=2, alpha=0.8,
                        scalex=False, scaley=False,
                    )
        if isinstance(feature, str):
            name = feature
        else:
            column = feature % self.n_features_in_
            name = (
                self.feature_names_in_[column]
                if hasattr(self, "feature_names_in_")
                else _feature_name(column)
            )
        ax.set(
            xlabel=name,
            ylabel=(
                "Change in log odds"
                if self.task_ == "classification"
                else "Change in prediction"
            ),
        )
        ax.legend()
        return ax
