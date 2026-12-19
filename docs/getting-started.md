# Getting started

## Install from PyPI

The current source requires Python 3.11+ and scikit-learn 1.6+. To install the
latest published release:

```bash
python -m pip install structured-linear
```

To try unreleased changes, install from GitHub `main`:

```bash
python -m pip install "structured-linear @ git+https://github.com/lcrmorin/structured-linear.git@main"
```

From a local checkout, run `python -m pip install .`.
For development, install the test and documentation extras from the checkout.

```bash
python -m pip install -e ".[test,docs]"
SCIPY_ARRAY_API=1 python -m pytest
python -m mkdocs build --strict
```

Set `SCIPY_ARRAY_API=1` before importing SciPy or scikit-learn when running
Array API tests. See [backend support](estimators.md#array-api-and-grid-search)
for supported array types and devices.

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

- [Pliable lasso](pliable.md) for slopes that vary with modifiers
- [Fused scorecards](fused.md) for adjacent bins that share an effect
- [Data-shared lasso](data-shared.md) for shared and segment-specific slopes
- [Category fusion](category-fusion.md) for grouping nominal segments with similar regression equations
- [Category grouping](groupers.md) for learning a reusable map before fitting a downstream model

## Save and reload a fitted pipeline

Use `save_model` to save a fitted estimator or the entire pipeline, including
preprocessing. The helper uses joblib and can reload existing joblib artifacts.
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
