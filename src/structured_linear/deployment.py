"""Bundle a fitted grouping pipeline, input schema and review artifacts."""

import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from numbers import Real
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from . import __version__
from .export import _scalar
from .groupers._transformers import _CategoryGrouper
from .persistence import (
    _atomic_output,
    _check_predictor,
    _json_bytes,
    _mapping_from_payload,
    _mapping_payload,
    _report_from_payload,
    _report_payload,
    _versioned,
)

_FORMAT = "structured-linear-deployment-bundle"
_MEMBERS = {
    "manifest.json",
    "category-map.json",
    "grouping-report.json",
    "model.joblib",
}


def _versions():
    dependencies = ("numpy", "scipy", "scikit-learn", "joblib", "array-api-compat")
    return {
        "python": platform.python_version(),
        "structured-linear": __version__,
        **{name: version(name) for name in dependencies},
    }


def _bundle_parts(pipeline):
    if (
        not isinstance(pipeline, Pipeline)
        or not pipeline.steps
        or not isinstance(pipeline[0], _CategoryGrouper)
    ):
        raise TypeError(
            "Expected a pipeline whose first step is a Structured Linear grouper."
        )
    _check_predictor(pipeline)
    grouper = pipeline[0]
    check_is_fitted(grouper, ["category_feature_", "category_map_", "grouping_report_"])
    names = getattr(grouper, "feature_names_in_", None)
    column = int(grouper.category_feature_)
    width = int(grouper.n_features_in_)
    schema = {
        "feature_names": list(names) if names is not None else None,
        "feature_count": width,
        "category_column": column,
        "numeric_columns": [i for i in range(width) if i != column],
        "handle_unknown": grouper.handle_unknown,
        "unknown_value": (
            int(grouper.unknown_value)
            if grouper.handle_unknown == "use_encoded_value"
            else None
        ),
    }
    return schema, grouper.category_map_, grouper.grouping_report_


@dataclass
class DeploymentBundle:
    """A fitted model and the inputs and grouping diagnostics it was saved with."""

    model: Pipeline
    schema: dict
    category_map: dict
    grouping_report: dict
    metadata: dict

    def validate_inputs(self, X):
        """Check column order, numeric inputs, and the saved unknown-category policy."""
        expected = self.schema["feature_names"]
        if expected is not None:
            columns = getattr(X, "columns", None)
            if columns is None or list(columns) != expected:
                raise ValueError(
                    f"Expected named input columns in this order: {expected!r}."
                )
        rows = np.asarray(X, dtype=object)
        if rows.ndim != 2 or rows.shape[1] != self.schema["feature_count"]:
            raise ValueError(f"Expected {self.schema['feature_count']} input columns.")
        for column in self.schema["numeric_columns"]:
            if any(not isinstance(value, Real) for value in rows[:, column]):
                name = expected[column] if expected is not None else column
                raise ValueError(f"Expected numeric values in column {name!r}.")
        for value in rows[:, self.schema["category_column"]]:
            label = _scalar(value)
            if (
                self.schema["handle_unknown"] == "error"
                and label not in self.category_map
            ):
                raise ValueError(f"Unknown category {label!r}.")

    def predict(self, X):
        """Validate raw inputs and predict with the saved pipeline."""
        self.validate_inputs(X)
        return self.model.predict(X)

    def predict_proba(self, X):
        """Validate raw inputs and return the saved classifier's probabilities."""
        self.validate_inputs(X)
        return self.model.predict_proba(X)


def save_bundle(pipeline, path, *, source_commit=None):
    """Save a fitted pipeline beginning with a Structured Linear category grouper.

    Save from the environment used to fit the pipeline. Pass source_commit
    to record the checkout revision for an unreleased package build.
    """
    schema, mapping, report = _bundle_parts(pipeline)
    if source_commit is not None and (
        not isinstance(source_commit, str) or not source_commit
    ):
        raise ValueError("source_commit must be a nonempty string or None.")
    manifest = {
        "format": _FORMAT,
        "version": 1,
        "versions": _versions(),
        "source_commit": source_commit,
        "schema": schema,
    }
    with (
        _atomic_output(path) as stream,
        ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive,
    ):
        archive.writestr("manifest.json", _json_bytes(manifest))
        archive.writestr("category-map.json", _json_bytes(_mapping_payload(mapping)))
        archive.writestr("grouping-report.json", _json_bytes(_report_payload(report)))
        with archive.open("model.joblib", "w", force_zip64=True) as model_stream:
            joblib.dump(pipeline, model_stream)


def load_bundle(path, *, strict_versions=True):
    """Restore a trusted bundle and check dependency versions before loading the model."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(_MEMBERS) or set(names) != _MEMBERS:
            raise ValueError("Unexpected deployment bundle contents.")
        manifest = _versioned(json.loads(archive.read("manifest.json")), _FORMAT)
        saved = manifest.get("versions")
        current = _versions()
        if not isinstance(saved, dict) or saved.keys() != current.keys():
            raise ValueError("Incomplete deployment bundle version metadata.")
        if strict_versions:
            differences = [
                f"{name} (saved {saved[name]}, installed {installed})"
                for name, installed in current.items()
                if saved[name] != installed
            ]
            if differences:
                raise ValueError("Bundle version mismatch: " + ", ".join(differences))
        mapping = _mapping_from_payload(json.loads(archive.read("category-map.json")))
        report = _report_from_payload(json.loads(archive.read("grouping-report.json")))
        model = joblib.load(BytesIO(archive.read("model.joblib")))
    schema, fitted_map, fitted_report = _bundle_parts(model)
    if (
        schema != manifest.get("schema")
        or mapping != fitted_map
        or report != fitted_report
    ):
        raise ValueError("Deployment metadata does not match the fitted grouper.")
    return DeploymentBundle(model, schema, mapping, report, manifest)
