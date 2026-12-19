"""Save category maps as JSON and fitted Python models as joblib artifacts."""

import json
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from sklearn.utils.validation import check_is_fitted

from .export import _scalar


@contextmanager
def _atomic_output(path):
    path = Path(path)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_bytes(payload):
    return (
        json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")


def _versioned(payload, format_name):
    if (
        not isinstance(payload, dict)
        or payload.get("format") != format_name
        or type(payload.get("version")) is not int
        or payload["version"] != 1
    ):
        raise ValueError(f"Unsupported {format_name} format.")
    return payload


def _pairs(mapping):
    if not isinstance(mapping, Mapping):
        raise TypeError("Expected a mapping from category labels to group labels.")
    return [[_scalar(label), _scalar(group)] for label, group in mapping.items()]


def _mapping_payload(mapping):
    return {
        "format": "structured-linear-category-map",
        "version": 1,
        "pairs": _pairs(mapping),
    }


def _mapping_from_payload(payload):
    payload = _versioned(payload, "structured-linear-category-map")
    return _mapping_from_pairs(payload.get("pairs"))


def _mapping_from_pairs(pairs):
    if not isinstance(pairs, list):
        raise ValueError("Expected a list of category and group pairs.")
    mapping = {}
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Expected a category label and group label per entry.")
        label, group = map(_scalar, pair)
        if label in mapping:
            raise ValueError(f"Duplicate category label: {label!r}")
        mapping[label] = group
    return mapping


def save_mapping(mapping, path):
    """Save a category map as versioned JSON, preserving numeric labels."""
    with _atomic_output(path) as stream:
        stream.write(_json_bytes(_mapping_payload(mapping)))


def load_mapping(path):
    """Load a versioned category-map JSON file."""
    with Path(path).open(encoding="utf-8") as stream:
        return _mapping_from_payload(json.load(stream))


def _report_payload(report):
    counts = report["category_counts"]
    data = dict(report, category_counts=_pairs(counts))
    scores = data.get("bic_by_group_count")
    if scores is not None:
        data["bic_by_group_count"] = _pairs(scores)

    def json_value(value):
        if isinstance(value, dict):
            return {key: json_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_value(item) for item in value]
        return None if value is None else _scalar(value)

    return {
        "format": "structured-linear-grouping-report",
        "version": 1,
        "report": json_value(data),
    }


def _report_from_payload(payload):
    data = _versioned(payload, "structured-linear-grouping-report").get("report")
    if not isinstance(data, dict) or "category_counts" not in data:
        raise ValueError("Expected a grouping report with category counts.")
    report = dict(data, category_counts=_mapping_from_pairs(data["category_counts"]))
    if report.get("bic_by_group_count") is not None:
        report["bic_by_group_count"] = _mapping_from_pairs(report["bic_by_group_count"])
    return report


def save_grouping_report(report, path):
    """Save a fitted grouping report as JSON with typed category labels."""
    with _atomic_output(path) as stream:
        stream.write(_json_bytes(_report_payload(report)))


def load_grouping_report(path):
    """Load a grouping report without deserializing a Python model."""
    with Path(path).open(encoding="utf-8") as stream:
        return _report_from_payload(json.load(stream))


def _check_predictor(model):
    if not callable(getattr(model, "predict", None)):
        raise TypeError("Expected a fitted predictor or pipeline.")
    check_is_fitted(model)


def save_model(model, path):
    """Save a fitted scikit-learn-style predictor or pipeline with joblib."""
    _check_predictor(model)
    with _atomic_output(path) as stream:
        joblib.dump(model, stream)


def load_model(path):
    """Restore a fitted Python model. Only load artifacts you trust."""
    return joblib.load(path)
