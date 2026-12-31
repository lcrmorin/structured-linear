"""Export fitted Structured Linear equations for scoring."""

import math

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ._category_fusion import _CategoryFusion
from ._fused import _FusedScorecard
from ._pliable import _host_input, _PliableBase
from ._shared import _DataSharedLasso
from .models._categorical_pliable import _CategoricalPliable
from .models._factories import _AutoEstimator


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("Export requires finite numeric or string values.")


def _equation(intercept, coefficients, columns):
    return {
        "intercept": _scalar(float(_host_input(intercept))),
        "terms": [
            {"columns": [column], "coefficient": _scalar(float(coefficient))}
            for column, coefficient in zip(columns, _host_input(coefficients))
        ],
        "lookups": [],
    }


def to_dict(model):
    """Return a JSON-compatible description of a fitted scoring equation."""
    if isinstance(model, _AutoEstimator):
        check_is_fitted(model)
        model = model.estimator_
    if not isinstance(model, (_CategoryFusion, _DataSharedLasso, _FusedScorecard, _PliableBase, _CategoricalPliable)):
        raise TypeError("Expected a Structured Linear estimator.")
    check_is_fitted(model)
    n_features = model.n_features_in_
    spec = {
        "version": 1,
        "features": list(getattr(model, "feature_names_in_", range(n_features))),
        "classes": [_scalar(label) for label in _host_input(getattr(model, "classes_", ()))],
    }
    if isinstance(model, _CategoricalPliable):
        if getattr(model, "splines_", None):
            raise ValueError(
                "Scoring dictionary v1 cannot represent spline bases. "
                "Use persistence.save_model to retain the fitted transformations."
            )
        columns = model.predictor_indices_.tolist()
        spec.update(
            segment_column=model.category_feature_,
            segments=[
                {"value": _scalar(row["category"]),
                 "equation": _equation(row["intercept"], row["slopes"], columns)}
                for row in model.effect_table()
            ],
            equation=(_equation(model.intercept_, model.coef_, columns)
                      if model.handle_unknown == "shared" else None),
        )
    elif isinstance(model, (_CategoryFusion, _DataSharedLasso)):
        segment = int(model.segment_feature_)
        columns = [i for i in range(n_features) if i != segment]
        shared = isinstance(model, _DataSharedLasso)
        intercept = _host_input(model.intercept_)
        intercepts = [intercept] * len(model.segments_) if shared else intercept
        coefficients = _host_input(model.segment_coef_ if shared else model.coef_)
        spec.update(
            segment_column=segment,
            segments=[
                {"value": _scalar(label), "equation": _equation(intercept, slopes, columns)}
                for label, intercept, slopes in zip(model.segments_, intercepts, coefficients)
            ],
            equation=_equation(intercept, model.shared_coef_, columns) if shared else None,
        )
    elif isinstance(model, _FusedScorecard):
        equation = _equation(model.intercept_, (), ())
        equation["lookups"] = [
            {"column": i, "values": [[_scalar(level), _scalar(score)]
                                     for level, score in zip(_host_input(levels), _host_input(scores))]}
            for i, (levels, scores) in enumerate(zip(model.bin_levels_, model.bin_scores_))
        ]
        spec["equation"] = equation
    else:
        equation = _equation(model.intercept_, model.coef_, range(n_features))
        modifiers = _host_input(model.modifier_indices_)
        equation["terms"].extend(
            {"columns": [int(i), int(j)], "coefficient": _scalar(float(coefficient))}
            for i, row in zip(
                _host_input(model.predictor_indices_), _host_input(model.interaction_coef_)
            )
            for j, coefficient in zip(modifiers, row)
        )
        spec["equation"] = equation
    return spec


def _literal(value):
    value = _scalar(value)
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return repr(value)


def to_sql(spec, columns=None, *, probability=False):
    """Compile a version-1 scoring dictionary to a quoted SQL expression.

    Use compatible SQL column types. A single column may not distinguish
    mixed text and numeric segment labels after values have been stored.
    """
    if spec["version"] != 1:
        raise ValueError("Unsupported scoring dictionary version.")
    columns = spec["features"] if columns is None else list(columns)
    if len(columns) != len(spec["features"]) or any(not isinstance(col, str) for col in columns):
        raise ValueError("Supply one SQL column name per model feature.")
    names = ['"' + col.replace('"', '""') + '"' for col in columns]

    def equation_sql(equation):
        if equation is None:
            return "NULL"
        parts = [_literal(equation["intercept"])]
        for term in equation["terms"]:
            factors = [f"({names[index]})" for index in term["columns"]]
            parts.append("(" + " * ".join([_literal(term["coefficient"]), *factors]) + ")")
        for lookup in equation["lookups"]:
            cases = " ".join(
                f"WHEN {_literal(value)} THEN {_literal(effect)}"
                for value, effect in lookup["values"]
            )
            parts.append(f"(CASE {names[lookup['column']]} {cases} ELSE NULL END)")
        return "(" + " + ".join(parts) + ")"

    result = equation_sql(spec["equation"])
    if "segment_column" in spec:
        text_labels = {isinstance(s["value"], str) for s in spec["segments"]}
        if len(text_labels) > 1:
            raise ValueError(
                "SQL export cannot preserve mixed text and numeric segment labels. "
                "Encode labels with a single type before fitting."
            )
        # In SQLite a bare column can coerce a WHEN literal to its own type.
        # Compare the stored value without column affinity, so a text label
        # such as "1" cannot match the numeric category 1 by accident.
        column = f"COALESCE({names[spec['segment_column']]}, NULL)"
        cases = " ".join(
            f"WHEN {_literal(segment['value'])} THEN {equation_sql(segment['equation'])}"
            for segment in spec["segments"]
        )
        result = f"(CASE {column} {cases} ELSE {result} END)"
    result = f"(CASE WHEN {' OR '.join(name + ' IS NULL' for name in names)} THEN NULL ELSE {result} END)"
    if probability:
        if len(spec["classes"]) != 2:
            raise ValueError("Probability export requires a binary classifier.")
        result = (
            f"(CASE WHEN {result} >= 0 THEN 1.0 / (1.0 + EXP(-({result}))) "
            f"ELSE EXP({result}) / (1.0 + EXP({result})) END)"
        )
    return result
