# Category fusion

These estimators are available starting in Structured Linear 0.2.0.

Use category fusion when some unordered groups might follow the same
equation. For example, you might start with one equation per loan purpose and
let the model give similar purposes the same intercept **and** slopes. Unlike
a fused scorecard, any pair of categories can merge, not just neighbors.

See [how scores become predictions](estimators.md#from-model-score-to-prediction)
for the shared regression and classification formulas.

## How the model decides what to merge

The penalty measures how far apart the equations are by comparing their
intercepts and slopes. A stronger penalty favors fewer distinct equations.

Write the coefficients for category $g$ as $b_g=(a_g,\beta_g)$, with
intercept $a_g$ and slopes $\beta_g$. Let $z_i=(1,x_i)$ and let $w_i$
be normalized sample weights. All three modes minimize

$$
\sum_i w_i\,\ell(y_i,z_i^\top b_{g_i})
+ \alpha\sum_{g<h}\lVert P_m(b_g-b_h)\rVert_2.
$$

The selector $P_m$ determines which differences incur a penalty.

| `fusion_mode` | $P_m b_g$ | What can still differ after fusion? |
| --- | --- | --- |
| `"full"` (default) | $(a_g,\beta_g)$ | Neither intercept nor slopes |
| `"slopes"` | $\beta_g$ | Each category retains its intercept |
| `"intercepts"` | $a_g$ | Each category retains its slopes |

For example, $1+2x$ and $4+2x$ incur zero slopes-only penalty.
Their full and intercept-only penalties are both $3\alpha$.
The [grouper guide](groupers.md#which-pair-merges-first) illustrates
how the same choice changes a merge **before** fitting a downstream model.
Category fusion estimates the coefficients and penalizes their differences
in a single fit.

`CategoryFusionRegressor` uses half squared error.
`CategoryFusionClassifier` uses binary logistic loss.
The intercept is the fitted score at zero for all numeric predictors.
To compare intercepts at a different reference, center the predictors at
that same reference across all categories. Scale predictors consistently
if their coefficients should contribute similarly to the penalty.

```python
import numpy as np
from structured_linear import CategoryFusion

X = np.array([
    [-1, "north"], [1, "north"],
    [-1, "west"], [1, "west"],
    [-1, "south"], [1, "south"],
], dtype=object)
y = [-1, 1, -1, 1, 4, 2]

model = CategoryFusion(task="regression", segment_feature=-1, alpha=0.01).fit(X, y)
print(dict(zip(model.segments_, map(int, model.cluster_labels_))))
print(model.predict([[0.5, "north"]]))
```

For a known segment $g$, the prediction score is
$\eta(x,g)=b_{g,0}+\sum_j x_j b_{g,j}$: use that segment’s intercept
and slopes. `segments_` gives the order of rows in `coef_` and entries
in `intercept_`.
`cluster_labels_` reports connected components of pairs within
`fusion_tol` in distance over the coefficients included in the fusion penalty.
Predictions use the fitted coefficients at solver precision. Prediction requires a segment seen
during fitting. For a shared fallback for unseen segments, see
[data-shared lasso](data-shared.md). The complete-graph penalty has quadratically many pairs
in the number of levels, so start with modest cardinality.

## Inspect the fitted equations

```python
rows = model.effect_table()
print(rows[0])  # Intercept and learned cluster ID for the first segment.
parts = model.predict_contributions(X)
np.testing.assert_allclose(parts.sum(axis=1), model.predict(X))
```

The table contains one row per segment and term, with the learned cluster
ID and coefficient. The intercept row has `feature=None`. Feature names
come from the fitted DataFrame when available, otherwise the table uses
zero-based input-column indices.

See the [prediction breakdown guide](estimators.md#explain-individual-predictions)
for the contribution column order and a classifier example.

This uses equal penalty weights for all category pairs for one categorical
predictor, with optional observation weights. The solver uses primal-dual
splitting. Method reference [Song, Zheng, Li and Xue (2025),
*Collapsing Categories for Regression with Mixed Predictors*](https://arxiv.org/abs/2511.06542).

## Fit a regularization path

Continue the regression example with an explicit grid of penalty strengths.

```python
for point in model.fit_path(X, y, alphas=[0.001, 0.01, 0.1, 0.3, 0.5, 1.0]):
    groups = dict(zip(point.segments_, map(int, point.cluster_labels_)))
    print(point.alpha, point.converged_, point.n_clusters_, groups)
```

![Category fusion path: two distinct equations through alpha 0.3, then one from alpha 0.5](category-fusion-path.svg)

*At the tested penalties, north and west share an equation from the start.
South joins them at `alpha=0.5`. The dots show independent fits, not the exact
point at which the groups merge.*

Each point is a fresh estimator fitted independently with the same settings
and optional sample weights. The returned list follows the supplied order.
Cluster IDs are local to each fit. Compare the sets of segments assigned
to each group rather than comparing the numeric IDs across fits.

See the [German Credit comparison](benchmark.md#category-fusion-on-german-credit)
for a path evaluated with cross-validation. Use
[`path_table`](model-tools.md#did-the-pair-ever-appear) to check which
candidate contained a particular group and how it scored on validation.

## Array API inputs

Numeric Array API inputs use the native namespace for solver iterations,
fitted coefficients, predictions, and contribution arrays. Regression and
classification are tested with strict arrays on CPU and simulated non-CPU
devices in float32 and float64. Category labels, row-selection metadata,
and the final cluster graph use CPU processing. The fitted cluster labels
are returned to the input device. See the [hardware support table](estimators.md#pytorch-hardware-verification)
for verified CUDA and Apple MPS configurations.

## Group categories before fitting

Use the [category groupers](groupers.md) when you need a fitted category map
before training a downstream model. The three supervised groupers can
run inside a scikit-learn pipeline and report the merge path.
[`FixedGrouper`](reusing-groups.md) applies a known map without a target.
