# Train and deploy a grouping pipeline

This example uses synthetic binary outcomes and three category levels.
The pipeline learns groups from the training rows, encodes the group IDs,
and fits a classifier. It also shows how an unseen category is handled
after deployment.

## Create the training data

Generate two categories with the same response profile and one category
with a higher baseline and an opposite slope. The numeric predictor varies within each category.

```python
import numpy as np

rng = np.random.default_rng(42)
categories = np.repeat(["online", "retail", "wholesale"], 120)
value = np.tile(np.linspace(-2, 2, 120), 3)
wholesale = categories == "wholesale"
log_odds = -0.5 + 0.6 * value + wholesale * (1.6 - 1.2 * value)
probabilities = 1 / (1 + np.exp(-log_odds))
y = np.where(rng.random(len(value)) < probabilities, "yes", "no")

X = np.empty((len(value), 2), dtype=object)
X[:, 0] = value
X[:, 1] = categories
```

## Tune the complete pipeline

The grouper infers binary classification from the string labels. The
predictor uses an explicit classification task so stratified validation
and probability scoring both have a clear task before fitting. Because the
grouper is a pipeline step, each fold learns a fresh map from its training
rows and targets. The group IDs go through one-hot encoding because they
represent nominal groups.

```python
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from structured_linear import Pliable, ResponseProfileGrouper

pipeline = Pipeline([
    ("groups", ResponseProfileGrouper(
        category_feature=1,
        n_groups=2,
        max_cells=4,
        min_leaf_rows=25,
        handle_unknown="use_encoded_value",
    )),
    ("encode", ColumnTransformer([
        ("numeric", StandardScaler(), [0]),
        ("group", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [1]),
    ])),
    ("model", Pliable(task="classification", modifier_features=[1, 2])),
])

search = GridSearchCV(
    pipeline,
    {"model__alpha": [0.01, 0.05, 0.2]},
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring="neg_log_loss",
    error_score="raise",
).fit(X, y)

fitted = search.best_estimator_
print("Selected alpha", search.best_params_["model__alpha"])
```

Column 0 is the scaled predictor. The two indicator columns are explicitly
designated as modifiers so both can change its slope. With a variable
number of groups, use [built-in categorical Pliable](segmentation.md) to
determine the modifier layout separately inside every fit.

The example tunes the prediction penalty while fixing the grouping count.
The cross-validation score serves model selection. Use an independent test
set to estimate final performance on a real dataset.

## Read the fitted grouping report

The fitted pipeline has a map learned during the refit on all supplied
training rows. Its category table shows each label's training count and
selected group. The merge table shows each merge and its cost.

```python
from pprint import pprint

grouper = fitted.named_steps["groups"]
pprint(grouper.category_table())
pprint(grouper.merge_table())
print("Groups selected", grouper.grouping_report_["selected_group_count"])
```

## Score known and unseen categories after reload

The grouper maps an unseen category to `-1` in this pipeline.
`OneHotEncoder(handle_unknown="ignore", sparse_output=False)` encodes that unseen group as all
zeros for the group indicators. The model still uses the numeric predictor
and intercept. This is the fallback behavior of this fitted pipeline.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from structured_linear.deployment import load_bundle, save_bundle

new_rows = [[0.5, "retail"], [0.5, "unseen"]]
group_codes = grouper.transform(new_rows)[:, 1]
assert group_codes[0] == grouper.category_map_["retail"]
assert group_codes[1] == -1

with TemporaryDirectory() as folder:
    path = Path(folder) / "scoring.zip"
    save_bundle(fitted, path)
    bundle = load_bundle(path)
    restored = bundle.predict_proba(new_rows)
    np.testing.assert_allclose(restored, fitted.predict_proba(new_rows))
    assert bundle.category_map == grouper.category_map_
    print(restored)
```

Probability columns follow the fitted predictor's class order. In this
example, `"yes"` is the second column. The temporary directory keeps the
example self-contained. Pass a persistent path to `save_bundle` when you
want to keep the bundle.

[Grouping options and report fields](groupers.md) · [Saving and exporting fitted artifacts](model-export.md)
