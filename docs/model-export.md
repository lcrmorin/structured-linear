# Save and export fitted artifacts

| Artifact | Use it for | API |
| --- | --- | --- |
| Fitted Python model or pipeline | Reproduce predictions with the original preprocessing and fitted methods in a compatible Python environment | `save_model`, `load_model` |
| Category map JSON | Reuse original category labels and group IDs in another workflow | `save_mapping`, `load_mapping` |
| [Predictor maps JSON](reusing-groups.md) | Preserve feature order, group IDs and optional reports and unknown-category policy | `save_maps`, `load_maps` |
| Deployment ZIP | Ship a fitted grouping pipeline, input schema, dependency versions, map, and report together | `save_bundle`, `load_bundle` |
| Grouping report JSON | Inspect the chosen groups, costs, and overlap constraints without loading the model | `save_grouping_report`, `load_grouping_report` |
| Scoring dictionary or SQL | Inspect fitted coefficients or score already-transformed rows outside Python | `to_dict`, `to_sql` |

See the [Python persistence examples](getting-started.md#save-and-reload-a-fitted-pipeline).
A saved pipeline that includes a grouper retains its fitted map and report.
A standalone map contains the labels and IDs. Keep the feature order and
preprocessing with any deployment that uses scoring equations.

For a `Pliable` model with fitted [spline effects](pliable.md#group-a-whole-spline),
use `save_model` and `load_model` to preserve the knots, centering, scaling
and maps. `to_dict` rejects these fits because the version-1 dictionary and
SQL exporter assume the supplied predictors are already transformed.

## Bundle a grouping pipeline

Save a fitted scikit-learn pipeline whose first step is a
[category grouper](groupers.md). The bundle preserves every later step,
including encoders, scalers, and the final predictor. Save it in the
environment where you trained it. Supply `source_commit` for a local
checkout when you know its revision.

```python
from structured_linear.deployment import load_bundle, save_bundle

save_bundle(pipeline, "scoring.zip")
bundle = load_bundle("scoring.zip")
predictions = bundle.predict(X_new)
```

For classifiers, use `bundle.predict_proba(X_new)` for probabilities.
The bundle checks the raw input column count, numeric columns, and the
unseen-category policy before calling the pipeline. If training used named
columns, prediction requires the same names in the same order. For an
unnamed input array, the caller supplies the columns in their original
positions. Numeric strings are rejected. Numeric missing values still
require downstream steps that handle them.

The ZIP contains `manifest.json`, `category-map.json`, `grouping-report.json`,
and `model.joblib`. The manifest records the bundle format version, input
schema, optional source commit, and versions of Python, Structured Linear,
NumPy, SciPy, scikit-learn, joblib, and array-api-compat. Loading checks
those versions by default. Use `strict_versions=False` only after verifying
prediction parity in the target environment. Only load trusted bundles.
The JSON map and report can be inspected independently of the Python model.

## Models with built-in grouping

Use `save_model` and `load_model` for `GroupedModel` and categorical `Pliable`.
Their fitted groupers are already part of the estimator. A generic
`GroupedModel` can wrap arbitrary predictors and has no SQL compiler.
With linear inputs only, categorical Pliable exports one equation per
original category. For a spline fit, preserve the complete Python model. Unknown
non-null labels use the common equation with `handle_unknown="shared"`
and return SQL `NULL` under the default error policy.

## Export scoring equations

Export the four structured penalty families without fitted spline bases using
`structured_linear.export.to_dict`. The result is a JSON-compatible
description of its scoring equation. It contains the fitted input order,
class labels, a schema version, and an equation made of an intercept,
weighted products of columns, and category or bin lookups. Segmented
models specify the equation for each segment and an optional fallback.

```python
import json
from structured_linear import FusedScorecardRegressor
from structured_linear.export import to_dict, to_sql

model = FusedScorecardRegressor().fit([[0], [0], [1], [1]], [0, 1, 4, 5])
spec = to_dict(model)
payload = json.dumps(spec, allow_nan=False)
expression = to_sql(json.loads(payload), columns=["risk_bin"])
print(expression)
```

For supported numeric Array API fits, `to_dict` copies fitted values to
the host. Keep SQL segment column types consistent with the training
labels. `to_sql` rejects a mix of text and numeric segment labels because
a database may treat `1` and `"1"` as the same value.

The SQL compiler takes the dictionary, so it can run without the original
fitted object. Pass SQL column names in fitted input order. If the fitted
input had string feature names, the compiler can use those by default.
The expression returns regression predictions or binary log odds. Pass
`probability=True` for the probability of `spec["classes"][1]`; the SQL
engine then needs `EXP`. Parity is tested against SQLite.

Apply the same preprocessing as during fitting. For instance, a scorecard
expression expects fitted bin codes. SQL returns `NULL` for missing inputs,
unknown scorecard bins, and unknown category-fusion segments. Data-shared
lasso uses its shared equation for unseen non-null segments. Unlike Python
prediction, the generated SQL does not raise or warn on an unknown bin:
monitor or reject `NULL` scores explicitly in the calling query.

Use [pipeline persistence](getting-started.md#save-and-reload-a-fitted-pipeline)
to retain preprocessing and fitted Python methods.
