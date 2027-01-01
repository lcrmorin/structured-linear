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
    # JSON object keys would turn numeric category labels into strings.
    for field in ("bic_by_group_count", "pooled_counts"):
        if report.get(field) is not None:
            data[field] = _pairs(report[field])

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
    for field in ("bic_by_group_count", "pooled_counts"):
        if report.get(field) is not None:
            report[field] = _mapping_from_pairs(report[field])
    return report


def save_grouping_report(report, path):
    """Save a fitted grouping report as JSON with typed category labels."""
    with _atomic_output(path) as stream:
        stream.write(_json_bytes(_report_payload(report)))


def load_grouping_report(path):
    """Load a grouping report without deserializing a Python model."""
    with Path(path).open(encoding="utf-8") as stream:
        return _report_from_payload(json.load(stream))


_MAPS_FORMAT = "structured-linear-feature-maps"


def _check_map_report(mapping, report):
    if not isinstance(report, Mapping) or not isinstance(
        report.get("category_counts"), Mapping
    ):
        raise TypeError("Expected a grouping report with category counts.")
    labels = report["category_counts"].keys()
    if report.get("selection") == "consensus":
        # Standalone partitions do not carry row counts. Their category
        # vector instead identifies the axes of the co-membership matrix.
        categories = report.get("categories", [])
        if (
            len(categories) != len(mapping)
            or set(categories) != mapping.keys()
            or "groups" not in report
        ):
            raise ValueError("Consensus categories do not match the saved map.")
        if not labels:
            labels = set(categories)
        if "pooled_counts" in report and report["pooled_counts"].keys() != labels:
            raise ValueError("Pooled counts do not match the saved map.")
    if mapping.keys() != labels:
        raise ValueError("Report categories do not match the saved map.")
    if "groups" in report:
        members = report["groups"]
        ids = report.get("group_ids", range(len(members)))
        partition = {
            label: code for code, labels in zip(ids, members, strict=True)
            for label in labels
        }
        if partition != mapping or sum(map(len, members)) != len(mapping):
            raise ValueError("Report groups do not match the saved map.")


def _validate_map_policy(policy):
    if policy is not None and (
        not isinstance(policy, str) or policy not in ("error", "shared")
    ):
        raise ValueError("handle_unknown must be 'error', 'shared' or None.")


def save_maps(maps, path, *, reports=None, handle_unknown=None):
    """Save predictor maps and optional grouping reports in versioned JSON.

    Pass a mapping from predictor names or indices to individual category
    maps, such as a fitted Pliable model's slope_maps_. Reports may cover
    just the varying slopes. Pass handle_unknown="error" or "shared" to
    record Pliable's prediction policy. The file preserves the order and
    types of the keys. Use save_model for coefficients and transformations.
    """
    _validate_map_policy(handle_unknown)
    if not isinstance(maps, Mapping) or not maps:
        raise ValueError("Expected a nonempty mapping of predictors to category maps.")
    if reports is None:
        reports = {}
    if not isinstance(reports, Mapping) or reports.keys() - maps.keys():
        raise ValueError("Reports must be keyed by predictors present in maps.")
    entries = []
    for name, mapping in maps.items():
        entry = {"feature": _scalar(name), "pairs": _pairs(mapping)}
        if name in reports:
            _check_map_report(mapping, reports[name])
            entry["report"] = _report_payload(reports[name])
        entries.append(entry)
    payload = {"format": _MAPS_FORMAT, "version": 1, "entries": entries}
    if handle_unknown is not None:
        payload["handle_unknown"] = handle_unknown
    with _atomic_output(path) as stream:
        stream.write(_json_bytes(payload))


def load_maps(path, *, return_reports=False, return_metadata=False):
    """Load predictor maps, optionally followed by reports and metadata.

    With return_metadata=True the last item is a dictionary containing
    feature_order (the map keys in saved order) and handle_unknown (None
    when unspecified). With both options, return (maps, reports, metadata).
    """
    with Path(path).open(encoding="utf-8") as stream:
        payload = _versioned(json.load(stream), _MAPS_FORMAT)
    policy = payload.get("handle_unknown")
    _validate_map_policy(policy)
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty list of predictor maps.")
    maps, reports = {}, {}
    for entry in entries:
        if not isinstance(entry, dict) or "feature" not in entry:
            raise ValueError("Expected a predictor map with a feature name or index.")
        name = _scalar(entry["feature"])
        if name in maps:
            raise ValueError(f"Duplicate predictor: {name!r}")
        maps[name] = _mapping_from_pairs(entry.get("pairs"))
        if "report" in entry:
            reports[name] = _report_from_payload(entry["report"])
            _check_map_report(maps[name], reports[name])
    if return_metadata:
        metadata = {"feature_order": list(maps), "handle_unknown": policy}
        return (maps, reports, metadata) if return_reports else (maps, metadata)
    return (maps, reports) if return_reports else maps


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
