# Getting started

## Installation

Structured Linear 0.4.0 requires Python 3.11+ and scikit-learn 1.6+.

```bash
python -m pip install "structured-linear==0.4.0"
```

### Plotting and DataFrames

The base installation fits splines, prints equations and extracts curve
values. To draw charts and run the [three-model comparison](sector-workflow.md),
add the plotting extra and pandas.

```bash
python -m pip install "structured-linear[plot]==0.4.0" pandas
```

[Try a spline model on simulated data](pliable.md#group-a-whole-spline)
or [explore sector groups in French accounts](sector-splines.md).

## Upgrading from 0.3.3

The model families and [explicit estimator classes](estimator-classes.md)
keep their existing import paths. Use the same installation command above
in a separate environment to compare predictions before switching over.

- **Weighted fits.** Automatic task detection ignores rows with zero weight.
  If that leaves only two distinct class labels, an older regression fit
  may now become a classifier. Use `task="regression"` for a numeric response
  with two possible values when you want regression.
- **Category maps.** Continue to read individual version-1 JSON maps with
  `load_mapping`. Use [`save_maps` and `load_maps`](reusing-groups.md)
  when each predictor has its own partition.
- **Fitted models.** Keep the original environment for scoring saved
  Python models. Joblib files have no cross-version compatibility guarantee.
  Deployment bundles check package and dependency versions by default.
  Before replacing a deployed fit, compare predictions on representative
  inputs, including rare categories and any supported fallbacks.
- **SQL.** Export now rejects segment labels that mix text and numbers.
  Choose a consistent label type before fitting. [Spline models](model-export.md)
  require Python persistence to preserve their fitted transformations.

## Fit a binary classifier

This example treats loan purpose as a segment label and scaled loan duration
as a numeric predictor.

```python
from structured_linear import DataSharedLasso

# Columns are scaled duration and loan purpose, in that order.
applications = [
    [-1.5, "car"], [-0.5, "car"], [0.5, "car"], [1.5, "car"],
    [-1.5, "household"], [-0.5, "household"],
    [0.5, "household"], [1.5, "household"],
]
bad_credit = [0, 0, 1, 1, 0, 1, 1, 0]
model = DataSharedLasso(task="classification", segment_feature=1, alpha=0.02).fit(applications, bad_credit)

new_applications = [[0.5, "car"], [0.5, "household"]]
print(model.predict_proba(new_applications)[:, 1])  # Probability of label 1.
```

Probability columns follow `classes_`. In a real workflow, fit any scaling
or binning on the training split before transforming new rows.

- [Independent group models](segmentation.md) for separate fitted equations with a pooled fallback
- [Pliable lasso](pliable.md) for numeric modifiers or [variable-specific category groups](segmentation.md#different-groups-for-different-slopes)
- [Fused scorecards](fused.md) for adjacent bins that share an effect
- [Data-shared lasso](data-shared.md) for shared and segment-specific slopes
- [Category fusion](category-fusion.md) for grouping nominal segments with similar regression equations
- [Category grouping](groupers.md) for learning a reusable map before fitting a downstream model

## Save and reload a fitted pipeline

Use `save_model` to save a fitted estimator or the entire pipeline, including
preprocessing. The helper uses joblib.
Only load model files from trusted sources, using matching dependency versions.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from structured_linear import Pliable
from structured_linear.persistence import load_model, save_model

pipeline = make_pipeline(StandardScaler(), Pliable(task="regression", alpha=0.01))
pipeline.fit([[0], [1], [2]], [0, 1, 2])
save_model(pipeline, "model.joblib")
restored = load_model("model.joblib")
print(restored.predict([[1.5]]))
```

## Save and reload a category map

Use the versioned JSON format to preserve original label types, including
numeric labels. Each grouper returns a map that can be saved directly.

```python
from structured_linear.persistence import load_mapping, save_mapping

save_mapping({"retail": 0, "online": 0, "wholesale": 1}, "groups.json")
category_map = load_mapping("groups.json")
```

## For contributors

Install the development dependencies, run the tests and build the documentation
from the repository root.

```bash
python -m pip install -e ".[test,docs]"
SCIPY_ARRAY_API=1 python -m pytest
python -m mkdocs build --strict
```

To create a wheel and source distribution in `dist/`, install `build` and
run `python -m build`.
