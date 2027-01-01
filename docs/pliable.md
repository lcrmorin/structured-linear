# Pliable lasso

Use `Pliable` when the effect of one predictor depends on another.
A sector can change the relationship between turnover and insolvency,
for example. Use `category_feature` for groups such as sectors and
`modifier_features` for numeric modifiers such as age.

See [how scores become predictions](estimators.md#from-model-score-to-prediction)
for the shared regression and classification formulas.

## A nominal modifier

Pass one column index or DataFrame column name with `category_feature`.
Other columns are numeric. Use [splines](#group-a-whole-spline) for
nonlinear effects and missing values. The model learns the label encoding
inside `fit`. With `grouper=...` it also learns a training-only map
from categories $c$ to slope groups $g(c)$. By default each observed
category has its own modifier. A grouper alone supplies its `category_feature`.
Use `modifier_features` separately for numeric modifiers.

$$
\eta(x,c) = b + a_{h(c)} + \sum_j x_j(\beta_j+\theta_{j,g(c)}).
$$

| `intercepts` | Baseline |
| --- | --- |
| `"group"` (default) | One offset per learned slope group |
| `"category"` | One offset per original category, even after slope grouping |
| `"shared"` | Only the common intercept $b$ |

The solver uses all group indicators symmetrically, gathering the active
group by index without building a dense one-hot matrix. A single group has
no interaction term. The default `intercept_penalty=0` leaves offsets
unpenalized. Positive values add $\frac{\lambda}{2}\sum_h a_h^2$ to the
mean-loss objective. The common intercept remains free. If a level has
only one class, merge that level, choose shared intercepts, or use positive
shrinkage. A conditional grouper may also need `on_single_class="pooled"`.

```python
from structured_linear import ConditionalEffectGrouper, Pliable

model = Pliable(
    category_feature=-1,
    grouper=ConditionalEffectGrouper(n_groups=3, mode="slopes"),
    intercepts="category", intercept_penalty=0.001,
    handle_unknown="shared", alpha=0.01,
).fit(X_train, y_train)
print(model.category_map_)
print(model.effect_table())
print(model.convergence_report_)
```

The effective intercepts and total slopes in `effect_table()` describe
the fitted equations. The decomposition into common and varying terms
can be nonunique, especially at zero penalty. `handle_unknown="error"`
is the default. `"shared"` uses $b+x^\top\beta$ for an unseen label without
refitting. `performance_table(X, y)` evaluates supplied rows by slope group.
`predict_contributions` places the offset in the category column and
assigns interactions to the numeric predictors.

Categorical Pliable uses CPU arrays and always includes the common intercept.
It accepts `alpha`, `l1_ratio`, `max_iter` and `tol`. Warm starts and Array API
devices apply to numeric modifiers. Weights affect the final Pliable fit.
The optional grouper uses each positive-weight row once, without scaling its
merge cost by weight. See [the worked comparison](segmentation.md).

## Variable-specific grouping

Use `category_feature` and `slope_groups` to let predictor $j$ have its
own category map $g_j$. The model fits all coefficients jointly.

$$
\eta(x,c) = b + a_{h(c)} + \sum_j x_j(\beta_j+\theta_{j,g_j(c)}).
$$

For a DataFrame with category column `"sector"`, the following choices
give different sharing patterns.

| `slope_groups` | Turnover and liquidity |
| --- | --- |
| `{"turnover": 3, "liquidity": 2}` | Three groups for turnover and two for liquidity |
| `{"turnover": 2, "liquidity": 2}` | Two groups each, with independently learned memberships |
| `{("turnover", "liquidity"): 2}` | One two-group partition for both slopes |
| `{"turnover": 2}` | Two turnover slopes and a common liquidity slope |

Use column names or indices in the **full input**, including the category
column when counting positions. Each numeric predictor may appear in only
one key. A count of one or an omitted predictor gives a common slope
without an interaction. Choose either `grouper` or `slope_groups`.

During each fit, the model estimates a ridge or logistic pilot per category
using all numeric predictors and a pilot penalty of one. For each requested
block it compares just that block’s contributions, centered over the
training predictors. Ward merging weights categories by training count.
For binary outcomes, a category with one observed class borrows the pooled
pilot. In this case, set a positive `intercept_penalty` to retain
category offsets or use `intercepts="shared"` for a single baseline.

With variable-specific maps, `intercepts="group"` and
`intercepts="category"` both retain the original category offsets.
`category_map_` holds the original category codes and `performance_table`
reports by category. Read `slope_maps_` by predictor name or original
column index for the fitted zero-based memberships. A common slope maps
every category to zero. Group IDs are local to each map. Inspect
`slope_reports_` for diagnostics on varying slopes. The `slope_groups`
and `slopes` lists in each `effect_table()` row follow numeric input order.

[Try the example with two crossing partitions](segmentation.md#different-groups-for-different-slopes).

To give each variable an explicit weight or limit how far apart the
original sector effects may be, use [JointGroups](multivariate.md).
An integer tuple setting compares the summed effects. `JointGroups`
compares each effect separately and adds their weighted costs.
To require enough training observations for each curve, set
[`min_group_size`, `min_group_fraction` or `min_group_events`](multivariate.md#minimum-rows-and-events)
on the joint block. These limits apply to the shared slope groups.
Individual category intercepts may still have very few observations.

## Consensus grouping

For a noisy partition, replace the integer count with
`ConsensusGroups` (0.5.0). Each training fold fits the spline basis
once and draws rows with replacement within each category. Every draw
has the original category counts. For binary outcomes, a single-class
category uses the pooled pilot for that draw. An entire draw missing
one class is retried. These are row-level draws. Use one independent
record per firm or design a separate entity-level resampling scheme.

```python
from structured_linear import ConsensusGroups, Pliable, Spline

model = Pliable(
    category_feature="sector",
    intercepts="category",
    intercept_penalty=0.001,
    splines={"turnover": Spline(), "liquidity": Spline()},
    slope_groups={"turnover": ConsensusGroups(3, n_resamples=20, random_state=510)},
    handle_unknown="shared",
    alpha=0.0002,
).fit(X_train, y_train)

print(model.slope_maps_["turnover"])
report = model.slope_reports_["turnover"]
print(report["categories"], report["co_membership"])
print(report["mean_ari"], report["pooled_counts"])
```

For each draw, refit the multivariate pilots and form the requested
number of Ward groups. With $B$ draws and sector assignments $g_b$,
the distance between sectors $i$ and $j$ is their disagreement rate

$$
d_{ij}=1-\frac{1}{B}\sum_{b=1}^{B}
  \mathbf{1}\{g_b(i)=g_b(j)\}.
$$

Average linkage joins the clusters with the lowest average pairwise
distance until the requested number remains. Each pair gets equal weight
at this stage. The final model learns coefficients on the original
training rows. Every turnover basis term uses the same consensus map.
Liquidity and the missingness flags have common effects. A tuple key can
specify a block of variables. Blocks with the same draw count and seed
reuse the same draws and pilots.

Read matrices in `categories` order. `pooled_counts` gives the number of
draws that substituted a pooled pilot for each category. `mean_ari` measures
agreement of the final map with its constituent draws. Those draws also
determined the final map. Use [cross-validation](model-selection.md#choose-by-loss-stability-and-complexity)
to assess agreement between independently fitted folds and check later
loss. The [full bootstrap report](group-diagnostics.md) refits the whole
estimator on each outer draw, including any inner consensus step.

## Group a whole spline

For regression or binary classification, `Spline` fits a nonlinear effect
for one numeric predictor. Give that predictor a single group count to
share its whole curve. You can keep a separate intercept for each category.

The example below fits two size curves and one common margin curve.
It uses NumPy and Matplotlib. See [installation](getting-started.md#plotting-and-dataframes)
for the optional plotting dependency.

```python
import matplotlib.pyplot as plt
import numpy as np
from structured_linear import Pliable, Spline

rng = np.random.default_rng(42)
sector = np.repeat(["A", "B", "C", "D"], 80)
size, margin = rng.normal(size=(2, len(sector)))
X = np.empty((len(sector), 3), dtype=object)
X[:, 0], X[:, 1], X[:, 2] = size, margin, sector
y = np.where(sector < "C", 1.0, -1.0) * np.tanh(size)
y += 0.4 * margin**2 + rng.normal(0, 0.1, len(sector))

model = Pliable(
    category_feature=2,
    splines={0: Spline(), 1: Spline()},
    slope_groups={0: 2},
    intercepts="category",
    alpha=0.005,
).fit(X, y)

print(model.formula("A"))
for curve in model.effect_curve(0, values=[-1, 0, 1]):
    print(curve["categories"], curve["effect"].round(3))

fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
labels = {r["group"]: ", ".join(r["categories"]) for r in model.effect_curve(0)}
model.plot_effect(0, ax=axes[0], group_labels=labels).set(xlabel="Size")
model.plot_effect(1, ax=axes[1]).set(xlabel="Margin")
plt.show()
```

![Two fitted size curves and a single shared margin curve on synthetic data](pliable-spline-example.png)

In this simulated example, A and B share the rising size curve and C
and D share the falling one. The margin curve is common to all four.
Each curve is zero at its training median.
[See how sectors share curves in French company accounts](sector-splines.md).

### From raw measurements to an equation

For each spline variable $j$, let $u_j(x)$ transform the observed input
and clip it to its training 1st and 99th percentiles. The default transform
is the identity. With `Spline(asinh_scale=s)` it is
$\operatorname{asinh}(x/s)$. Let $r_j$ be the median of the clipped
training values and $B_{jk}$ a cubic basis function. Define

$$
z_{jk}(x)=
\frac{B_{jk}(u_j(x))-B_{jk}(r_j)}
{\max\{0.05,\ \operatorname{sd}_{\mathrm{train}}(B_{jk})\}} .
$$

Five training quantile knots give six basis columns when all knots
are distinct. Repeated knots collapse. At least two distinct knots
must remain. Missing values use the median, so their centered basis
columns are zero. A separate indicator $m_j$ captures missingness.
With original category intercepts $b_c$ and all inputs represented
as splines, the equation is

$$
\eta(x,c)=b_c+\sum_j \left[
\delta_j m_j+\sum_k z_{jk}(x_j)
\left(\beta_{jk}+\theta_{jk,g_j(c)}\right)\right].
$$

For regression $\eta$ is the prediction. For classification it is the
log odds of `classes_[1]`. All basis columns of predictor $j$ use the same
map $g_j$. The penalty acts on each basis column separately, so a
whole curve can share one map even when some coefficients shrink to zero.
The missingness coefficient $\delta_j$ is common to all categories.
Inputs outside `splines` stay linear and must be finite.

| Option | What the model learns |
| --- | --- |
| `slope_groups={}` | One common curve for each variable |
| `slope_groups={0: 2, 1: 2}` | Two groups per variable with separate maps |
| `slope_groups={(0, 1): 2}` | One partition used by both variables |
| `slope_groups=None` | One curve per category, or per group if a grouper is supplied |

Use original column names or indices throughout. Each fit clones the
spline specifications. Knots and grouping use positive-weight training
rows once each. The final fit uses their weights. With an explicit
grouper, it receives the expanded predictors. Inside cross-validation
pass the raw features to the estimator to keep these steps fold-local.

### Inspect a fitted equation

- `model.formula(category, precision=6)` returns the effective coefficients
  as a string. `B(name)` denotes the vector of centered, scaled columns
  defined above. `missing(name)` is one for a missing measurement.
- `model.splines_[feature]` exposes the trained `knots_` on the transformed
  scale and `reference_`, `lower_` and `upper_` in the input units.
- `model.effect_table()` pairs expanded `terms` with `slopes` and, for
  variable-specific maps, `slope_groups`. A missing indicator follows each
  spline block. `predict_contributions(X)` adds those terms back together
  for each original predictor, including its indicator.
- `model.effect_curve(feature, values=None)` returns records with
  `group`, `categories`, `values` and `effect`. Curves show the change
  in prediction or log odds from the observed training median. For a
  linear term, supply a grid and use zero as the reference.
- `model.plot_effect(feature, values=None, ax=None, group_labels=None, show_support=False)`
  draws one line per group and returns the axes. Use the same grid in
  original units to compare fits. Set `group_labels` to a dictionary of
  group IDs and display names. This changes only the legend. Groups
  absent from the dictionary keep their default labels. Set
  `show_support=True` to show the observed range and nonmissing count
  of each group.

Use [group diagnostics](group-diagnostics.md) for missingness, event counts,
performance and bootstrap stability by predictor. The [worked comparison](sector-workflow.md)
shows how to inspect multiple fits on the same companies. Use
[`save_maps`](reusing-groups.md) to keep all predictor maps together.

Use [Python persistence](model-export.md) for a spline model. The current
scoring dictionary and SQL format cannot encode its basis transformations.

## Numeric modifier input

For repeated numeric fits, `warm_start=True` can reuse the previous
solution when the task, classes, column layout and array backend remain
compatible. This also applies with automatic task detection. Independent
`fit_path` candidates start from fresh clones.

Use `Pliable(modifier_features=[...])` to choose numeric modifiers.
The remaining columns are predictors. The model score is

$$
\eta(x,z) = b + z^\top\gamma + \sum_j x_j(\beta_j + z^\top\theta_j).
$$

## Key parameters

`alpha` controls penalty strength and `l1_ratio` controls interaction sparsity.
With $r=\texttt{l1\_ratio}$, the penalty added to the average loss is

$$
\alpha\left[(1-r)\sum_j
\left(\sqrt{\beta_j^2+\lVert\theta_j\rVert_2^2}
+\lVert\theta_j\rVert_2\right)+r\sum_{j,k}|\theta_{jk}|\right].
$$

The fitted slope of predictor $j$ at modifier values $z$ is
$\beta_j+z^\top\theta_j$. The intercept $b$ and modifier main effects
$\gamma$ are unpenalized. With no modifiers, the penalty reduces to
$\alpha(1-r)\lVert\beta\rVert_1$. Scale inputs upstream when their units differ.

When choosing `alpha` and `l1_ratio`, inspect both validation loss and the
interactions that remain. A coefficient in `coef_` is the predictor effect
at zero for all its modifiers. Center numeric modifier columns at a meaningful
reference if that baseline matters to the interpretation.

## Fitted outputs

For numeric modifiers, use `coef_` for input-column main effects and `interaction_coef_` for modifier
interactions. Its rows follow `predictor_indices_` and columns follow
`modifier_indices_`. Both estimators support sample weights and warm starts.
See the [worked example](real-data-example.md) for conditional slopes and paths.

### Convergence diagnostics

Both input formats expose `convergence_report_` with iteration count,
iteration limit, objective, achieved relative stationarity residual,
tolerance and stop reason. A `max_iter` stop issues `ConvergenceWarning`.
Check scaling, one-class groups and the achieved residual before comparing
coefficients. The residual measures optimization accuracy, not model quality.

## Prediction behavior

At prediction time, use the same numeric columns and modifier encoding. The classifier returns probabilities in `classes_` order.

## Regression and classification example

```python
from structured_linear import Pliable

X = [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]]
reg = Pliable(task="regression", modifier_features=[1], alpha=0.05)
reg.fit(X, [0, 1, 2, 0, 2, 4])
clf = Pliable(task="classification", modifier_features=[1], alpha=0.05)
clf.fit(X, [0, 0, 1, 0, 1, 1])
print(reg.interaction_coef_, clf.predict_proba(X))
```

## Experimental Array API inputs

For numeric modifiers, `Pliable` accepts dense arrays exposing `__array_namespace__` with
`float32` or `float64` features. The end-to-end path is tested with
`array-api-strict` on CPU. For classification, supply numeric or boolean
labels on the array backend, or string labels in a NumPy array. Use the same
feature namespace, dtype, and device at fit and prediction time.

```python
import array_api_strict as xp
from structured_linear import Pliable

X = xp.asarray([[0., 0.], [1., 0.], [2., 0.], [0., 1.], [1., 1.], [2., 1.]])
y = xp.asarray([0., 1., 2., 0., 2., 4.])
model = Pliable(task="regression", modifier_features=[1], alpha=0.02).fit(X, y)
prediction = model.predict(X)
```

Predictions, coefficient arrays, and fitted column-index arrays stay in the
input namespace and on the input device. With string targets, `classes_`
and `predict` return NumPy arrays while class probabilities stay on the
feature device. With numeric Array API labels, `classes_` stays on the
target device and predictions stay on the feature device. Scalar diagnostics such as `objective_` are Python values. This support covers
direct fit and inference calls. Both estimators also work with
`GridSearchCV` using scikit-learn's default scoring and integer `cv`
on `array-api-strict` CPU arrays with dispatch enabled.

Set `SCIPY_ARRAY_API=1` before starting Python with scikit-learn 1.6.
Using the arrays from the example above:

```python
from sklearn import config_context
from sklearn.model_selection import GridSearchCV

with config_context(array_api_dispatch=True):
    search = GridSearchCV(
        Pliable(task="regression", modifier_features=[1]),
        {"alpha": [0.02, 0.2]},
        cv=3,
    ).fit(X, y)
    prediction = search.predict(X)
```

For PyTorch inputs, numeric `Pliable` supports float32 and float64 on
CUDA and float32 on Apple Silicon MPS. See the [device support table](estimators.md#pytorch-hardware-verification)
for details.

Reference [Tibshirani and Friedman, *A Pliable Lasso*](https://arxiv.org/abs/1712.00484) (DOI: `10.1080/10618600.2019.1648271`).

See the [prediction breakdown guide](estimators.md#explain-individual-predictions) for per-row predictor contributions.
