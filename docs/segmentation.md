# Share slopes or fit one model per group

A category map answers which labels belong together. The downstream model
decides which coefficients they share. For example, two sectors can respond
similarly to a liquidity change while having different baseline risks.

| Question | Fit |
| --- | --- |
| Can each group support its own equation? | `GroupedModel(LogisticRegression(), grouper=...)` |
| Should related groups borrow information? | `Pliable(grouper=..., intercepts="group")` |
| Should each original category keep its baseline? | `Pliable(grouper=..., intercepts="category")` |
| Do only the slopes vary? | `Pliable(grouper=..., intercepts="shared")` |
| Can two slopes have different category groups? | `Pliable(category_feature=-1, slope_groups={0: 2, 1: 2})` |

Both estimators clone their grouper inside `fit`. Pass raw labels and finite
numeric predictors. Fit any upstream preprocessing inside the training fold.
A supplied map learned on all rows would leak information into validation.

For an externally defined partition, use [`FixedGrouper`](reusing-groups.md).
Compare the two models using [paired scores](evaluation.md) on identical
rows. Use `performance_table` for per-group event counts, discrimination
and calibration. Both estimators accept `entity_ids` for distinct counts.

## What changes in the equation?

Let $c$ be the original label and $g(c)$ its group. With a linear or
logistic base estimator, `GroupedModel` fits a complete equation for
each supported group. A joint `Pliable` fit can keep a baseline for
each label while sharing slopes within that same partition.

$$
\begin{aligned}
\eta_{\mathrm{local}}(x,c) &= b_{g(c)} + x^\top w_{g(c)},\\
\eta_{\mathrm{joint}}(x,c) &= b+a_c+x^\top(\beta+\theta_{g(c)}).
\end{aligned}
$$

The joint slope combines a common term $\beta$ and a group adjustment.
For regression, $\eta$ is the prediction. For classification, $\eta$ is
the log odds. The dots below mark the intercepts in the
[worked example](#reading-the-two-fits).

![The independent fit has two lines. Pliable gives A and B parallel rising lines and C and D parallel falling lines, each with its own intercept.](segmentation-lines.png)

## Try both models on the same categories

This synthetic example has four labels, two slope patterns and different
baseline levels. The target is a binary string label. The first column is a
numeric predictor centered at the reference value zero.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from structured_linear import ConditionalEffectGrouper, GroupedModel, Pliable

rng = np.random.default_rng(42)
sector = np.repeat(["A", "B", "C", "D"], 300)
x = rng.normal(size=len(sector))
baseline = np.where(np.isin(sector, ["A", "C"]), -1.0, 0.4)
slope = np.where(np.isin(sector, ["A", "B"]), 1.5, -1.5)
probability = 1 / (1 + np.exp(-(baseline + slope * x)))
y = np.where(rng.random(len(x)) < probability, "yes", "no")
X = np.empty((len(x), 2), dtype=object)
X[:, 0], X[:, 1] = x, sector
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.25, stratify=sector, random_state=5
)

groups = ConditionalEffectGrouper(mode="slopes", n_groups=2)
joint = Pliable(
    task="classification", category_feature=1, grouper=groups,
    intercepts="category", intercept_penalty=0.001,
    handle_unknown="shared", alpha=0.01,
).fit(X_train, y_train)
local = GroupedModel(
    LogisticRegression(), group_feature=1, grouper=groups,
    min_samples=40, min_events=5, min_non_events=5,
    fallback="pooled",
).fit(X_train, y_train)

assert local.category_map_ == joint.category_map_
print(joint.category_map_)
print(joint.effect_table())
print(local.group_table())
print(local.effect_table())
for model in (joint, local):
    print(model.performance_table(X_valid, y_valid))
```

Read the intercept at the same predictor values in every category. For
classification these coefficients describe log odds. The joint fit reports
each original category's effective intercept and total slopes in numeric
input order. The independent fit has one equation per group, so labels
in the same group get identical scores at identical predictor values.
To compare both approaches with the same intercept structure, also fit
`joint` with `intercepts="group"`.

### Reading the two fits

Here is the rounded output from the fixed two-group example. Use the
memberships to identify a group because its numeric ID depends on row order.

| Label | Joint intercept | Joint slope | Independent intercept | Independent slope |
| --- | ---: | ---: | ---: | ---: |
| A | −0.943 | 1.269 | −0.365 | 1.444 |
| B | 0.237 | 1.269 | −0.365 | 1.444 |
| C | −0.712 | −1.064 | −0.184 | −1.132 |
| D | 0.330 | −1.064 | −0.184 | −1.132 |

For A and B the joint fit gives the same change in log odds for a unit
increase in the predictor. At zero the estimated probabilities are about
28% and 56%. The independent fit uses one complete equation for A and B
and gives both about 41% at zero. These differences follow from which
coefficients each model is allowed to share. This synthetic example
illustrates the interpretation and does not establish a performance ranking.

## Different groups for different slopes

Suppose A and B have the same turnover slope, while A and C have the same
liquidity slope. A single partition would need four groups to reproduce
both patterns. With `slope_groups`, Pliable learns a separate partition for
each predictor in a single model. The intercepts can still vary by category.

This regression example uses every combination of three binary inputs
within each category. The third slope is common to all four categories.

```python
from itertools import product

from structured_linear import Pliable

rows, target = [], []
for k, sector_name in enumerate("ABCD"):
    turnover_slope = 2 if sector_name in "AB" else -2
    liquidity_slope = 1 if sector_name in "AC" else -1
    for turnover, liquidity, margin in product([-1, 1], repeat=3):
        rows.append([turnover, liquidity, margin, sector_name])
        target.append(
            0.2 * k + turnover_slope * turnover
            + liquidity_slope * liquidity + 0.5 * margin
        )

crossed = Pliable(
    task="regression", category_feature=3, intercepts="category",
    slope_groups={0: 2, 1: 2, 2: 1}, alpha=0.01,
).fit(rows, target)

turnover_map = crossed.slope_maps_[0]
liquidity_map = crossed.slope_maps_[1]
assert turnover_map["A"] == turnover_map["B"] != turnover_map["C"]
assert liquidity_map["A"] == liquidity_map["C"] != liquidity_map["B"]
for row in crossed.effect_table():
    print(row["category"], row["slope_groups"], row["slopes"])
```

For the two partitions in this example, the fitted equation has the form

$$
\eta(x,c)=b_c + w_{T,g_T(c)}T + w_{L,g_L(c)}L + w_M M.
$$

Turnover $T$ uses the A–B and C–D pairs. Liquidity $L$ uses A–C and
B–D. Margin $M$ has a common slope. The [sector map](group-diagnostics.md#crossed-groups)
shows the same idea for whole curves.

For a comparison with the same number of slope coefficients, use
`slope_groups={(0, 1): 2, 2: 1}`. This gives turnover and liquidity a
single two-group partition. Both designs have two turnover slopes, two
liquidity slopes and one margin slope, plus four category intercepts.
Separate partitions allow more choices of membership. Compare validation
loss with the maps learned independently inside each training fold.

See [variable-specific grouping](pliable.md#variable-specific-grouping)
for named columns, pilot fitting and diagnostics.

To share a nonlinear effect, use [one map for an entire spline](pliable.md#group-a-whole-spline).
The [French company example](sector-splines.md) keeps each sector's intercept
while sharing different curves for turnover and financial autonomy.

## Independent models and fallback

`GroupedModel` accepts a cloneable scikit-learn regressor or binary classifier.
It takes the task from that estimator. Without a grouper it uses the original
labels. The `group_feature` parameter selects a column by name or position
and overrides the grouper’s column. The base estimator receives a numeric
array in original order with that column removed.

Support thresholds apply **after** merging. For binary targets, events count
the second sorted class. The thresholds above are illustrative. With
`fallback="pooled"`, the estimator fits one additional clone on every
training row. It scores unseen categories and groups below the thresholds.
`fallback="error"` rejects those cases. A failed optimizer or a grouper
that cannot fit still surfaces the failure.

```python
new_rows = [[0.5, "A"], [0.5, "new"]]
print(local.predict_groups(new_rows))  # None marks the pooled equation.
print(local.predict_proba(new_rows))
print(joint.predict_proba(new_rows))
```

The two fallbacks differ. `joint` uses the common intercept and slopes from
the joint optimization. `local` uses its separately fitted pooled model.
To inspect support and decisions, read `local.group_table()`. The fitted
estimators live in `models_` and `pooled_model_`. For a simple linear
estimator, `effect_table()` gives one row per coefficient with `feature=None`
for the intercept. Other estimators can still predict without an equation
table. Save either estimator with [Python persistence](model-export.md).

## Tune the grouping and the model together

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold

search = GridSearchCV(
    joint,
    {"grouper__n_groups": [1, 2, 4], "alpha": [0.003, 0.01]},
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=12),
    scoring="neg_log_loss", error_score="raise",
).fit(X_train, y_train)
chosen = search.best_estimator_
print(search.best_params_)
print(chosen.convergence_report_)
print(chosen.performance_table(X_valid, y_valid))
```

For the independent model use `estimator__C` to tune logistic regression.
Select only attainable group counts and check convergence on training
folds. `error_score="raise"` catches exceptions. To reject unconverged
fits, turn `ConvergenceWarning` into an error during selection.
For repeated entities use an entity-disjoint splitter. For time series
respect the observation and outcome dates. Keep the final test cohort
outside all tuning and calibration.

The performance table uses supplied evaluation rows. It reports RMSE and
MAE for regression. Binary classifiers report accuracy, events and observed
rates, plus AUC, log loss, Brier score and mean probability when available.
AUC is undefined for one-class subsets. Unknown categories share a
`group=None` row. Inspect group sizes before interpreting the differences.

## Check the map

For a standalone supervised grouping rule on unexpanded predictors,
inspect the fitted grouper as below. With splines or variable-specific
maps, use [`joint.stability_report`](group-diagnostics.md#stability)
instead to refit preprocessing on the raw rows.

```python
report = joint.grouper_.stability_report(
    X_train, y_train, n_resamples=20, random_state=6
)
print(report["categories"])
print(report["co_membership"])
print(report["joint_counts"])
print(report["n_failed"])
```

The report repeats grouping with settings held fixed. It measures the
stability of this grouping procedure conditional on those settings.
Read the [grouper guide](groupers.md) for missing categories, bootstrap
failures and resampling entire entities.
