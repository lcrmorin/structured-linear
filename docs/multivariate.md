# Multivariate grouping and binning

A sector map assigns a **sector** to a group. A numeric bin assigns a
**row** to a region. Two firms with the same NAF sector always share the
first assignment. Their accounts can put them in different numeric bins.

| Question | Tool | Result |
| --- | --- | --- |
| Can turnover and autonomy follow different sector maps? | [Separate slope groups](pliable.md#variable-specific-grouping) | One map per predictor |
| Which sectors can share their combined score? | `slope_groups={("turnover", "autonomy"): 2}` | One map based on the sum of both effects |
| How can we keep both effects similar within each group? | [JointGroups](#one-map-for-several-effects) | One map with per-variable weights and optional limits |
| How can each shared curve have enough observations? | [Minimum rows and events](#minimum-rows-and-events) | A floor on training support for each group |
| When does turnover matter only at low autonomy? | [MultivariateBinner](#joint-numeric-bins) | A set of numeric regions with conditional thresholds |

These examples use **simulated data**. For a comparison of shared
curves with separate sector maps, see the [BODACC study](model-selection.md#expanding-time-folds).

## One map for several effects

Suppose four sectors have the following slopes. A and B have identical
turnover slopes, but A and C have identical autonomy slopes. Which
difference should decide the map?

| Sector | Turnover slope | Autonomy slope |
| --- | ---: | ---: |
| A | 8 | 1 |
| B | 8 | −1 |
| C | −8 | 1 |
| D | −8 | −1 |

```python
import numpy as np
import pandas as pd
from structured_linear import JointGroups, Pliable

grid = np.tile([[-1, -1], [-1, 1], [1, -1], [1, 1]], (32, 1))
X = pd.DataFrame(grid, columns=["turnover", "autonomy"])
X["sector"] = np.repeat(list("ABCD"), 32)
y = (np.where(X.sector.isin(["A", "B"]), 8, -8) * X.turnover
     + np.where(X.sector.isin(["A", "C"]), 1, -1) * X.autonomy)

def joint_fit(weights, limits=None):
    spec = JointGroups(2, weights=weights, max_difference=limits)
    return Pliable(
        category_feature="sector",
        intercepts="category",
        slope_groups={("turnover", "autonomy"): spec},
    ).fit(X, y)

turnover_first = joint_fit((3, 1))
autonomy_first = joint_fit((1, 3))
constrained = joint_fit((3, 1), (None, 0.5))
report = constrained.slope_reports_["turnover"]
print(report["groups"], report["variables"])
print(report["merges"][0]["cost_by_predictor"])
```

Weights and limits follow **tuple order**. Both predictors use the same
map. Each group still has a separate coefficient for each predictor,
and every sector keeps its own intercept. With
`splines={"turnover": Spline(), "autonomy": Spline()}`, the same
specification groups both entire curves. Missing-value indicators remain
shared. Other predictors can have their own maps.

| Weights | Autonomy limit | Sector groups | Turnover cost | Autonomy cost |
| --- | --- | --- | ---: | ---: |
| 3 to 1 | None | AB, CD | 0.00 | 0.25 |
| 1 to 3 | None | AC, BD | 0.25 | 0.00 |
| 3 to 1 | 0.5 | AC, BD | 0.75 | 0.00 |

![Limiting autonomy differences forces the more costly turnover merge.](joint-groups.png)

The pilot ridge fit shrinks these slopes by $32/33$. In the first map
the autonomy effects within AB differ by $2(32/33) \approx 1.94$.
A limit of 0.5 forbids that pair even when turnover gets three times
the weight. Adding a tight turnover limit as well could leave all four
sectors separate. By default a blocked search raises an error.
Use `on_infeasible="stop"` to keep extra groups and inspect
`selected_group_count` and `stop_reason`. A greedy search can stop
even if a different sequence of merges could have reached the target.

### What the weights measure

Fit regularized category pilots using all numeric predictors in the
training fold. Let $s_{cj}$ be category $c$'s centered effect for
predictor $j$ evaluated on the same $n$ training rows. For a spline,
sum its basis contributions before comparing effects. Use the root
mean square norm $\lVert v\rVert_n^2 = \sum_i v_i^2/n$. With category
counts $n_c$ and count-weighted averages $\bar s$, define

$$
T_j=\sum_c n_c \lVert s_{cj}-\bar s_j\rVert_n^2,
\qquad
\Delta_j(A,B) = \frac{n_A n_B}{n_A+n_B}
\frac{\lVert\bar s_{Aj}-\bar s_{Bj}\rVert_n^2}{T_j}.
$$

Among allowed pairs, merge the one minimizing
$\sum_j w_j \Delta_j(A,B)$, with weights normalized to sum to one.
The weighted sum keeps opposing effects from canceling. Every variable
gets one weight regardless of its units or number of spline terms.
A variable with $T_j=0$ contributes zero. Equal weights can amplify a
noisy, nearly constant effect. Check dispersion and stability before
giving it equal influence.

- `within_fraction` is the accumulated fraction of a variable's
  between-sector variation lost by sharing. `cost` multiplies this by
  its weight. This bounds its total cost, though one variable can still
  drive a particular merge. `cost_by_predictor` breaks down each step.
- `max_difference` checks **every pair** of original sectors in a proposed
  group, even for zero-weight variables. `largest_difference` reports the
  largest retained pairwise gap. Limits use the RMS of centered pilot
  effects in response units or log odds. They apply before the final
  Pliable fit. They do not bound pointwise errors or predicted risks.
- A single sector map is useful when one operational segment must drive
  several decisions. If effects genuinely cross, the simpler map can lose
  signal, as in this example. Compare with separate maps and shared
  effects on the same assessment rows.

## Minimum rows and events

**Since 0.5.1.** A group with many rows can still have few
events. Use `min_group_size` for an absolute row count,
`min_group_fraction` for a share of the training fold, or both.
For binary classification, `min_group_events` gives a separate lower
bound on observations of `classes_[1]`. Check that this label is the
outcome you intend to count.

Let $n$ be the number of training rows with positive sample weight. Each
of those rows counts once, regardless of its weight or whether the same
company appears on other rows. For an absolute minimum $m$, a fraction
$f$ and an event minimum $e$, each group $G$ must satisfy

$$
n_G = \sum_{c\in G} n_c \ge \max(m,\lceil fn\rceil),
\qquad
E_G = \sum_{c\in G} E_c \ge e.
$$

Here $E_c$ counts events in category $c$. Leave a limit at `None` to
omit it. Specify counts as positive integers and the fraction in
$(0,1]$. For regression, use only row limits.

### A binary example

Reuse the four-sector grid above. A and B have two events each, while C
and D have twelve each. Sectors with similar turnover effects would form
AB and CD, leaving just four events in AB. With a minimum of ten events,
each group needs one of the two higher-event sectors.

```python
rank = X.groupby(["sector", "turnover"]).cumcount()
low = X.sector.isin(["A", "B"])
event = ((low & (X.turnover > 0) & (rank < 2)) |
         (~low & (X.turnover < 0) & (rank < 12)))
labels = np.where(event, "yes", "no")

spec = JointGroups(
    2, min_group_size=40, min_group_fraction=0.40, min_group_events=10,
)
binary = Pliable(
    category_feature="sector",
    intercepts="category",
    slope_groups={("turnover", "autonomy"): spec},
).fit(X, labels)

joint = binary.slope_reports_["turnover"]
support = joint["support"]
print(binary.classes_[1], joint["groups"], support["moved"])
for members, rows, events in zip(joint["groups"], support["counts"], support["events"]):
    print(members, rows, events)
assert support["min_group_size"] == 52
assert min(support["events"]) == 14
```

With 128 rows, the fraction requires at least 52 rows per group.
Each fitted group contains 64 rows and 14 events. Read `counts` and
`events` in the same order as `groups`. The event minimum alone does
not guarantee any non-events. Inspect [both class counts](group-diagnostics.md#count-observations-and-companies)
before interpreting a group.

### How the minimum changes the map

The model keeps the ordinary Ward map if every group meets the requested
minimums. Otherwise it searches for an assignment that moves as few
training rows as possible. Each category stays intact, and every
`max_difference` limit remains in force. The report's `moved` count
measures changed rows after matching group labels. Among assignments
with the same number of changes, the model prefers lower weighted
within-group dispersion using the scaling above.

For $K$ groups, check that the fold contains at least
$K\max(m,\lceil fn\rceil)$ rows and, for classification with an event
minimum, at least $Ke$ events. These totals alone cannot guarantee
feasibility because categories are indivisible and some pairs may be
forbidden. The minimums remain mandatory with `on_infeasible="stop"`.
An infeasible assignment raises `ValueError`.

The exact search can be expensive with many categories. It raises
`RuntimeError` if it reaches its limit of 1,000,000 partial or complete
assignments before proving optimality or infeasibility. No search is
needed if the initial map meets the minimums. Refit the entire model
inside each fold and compare [membership stability](group-diagnostics.md)
alongside predictive loss. The limits apply only to training data.

## Joint numeric bins

Consider 36 simulated companies on a grid. Low autonomy matters, and
turnover matters only among those with low autonomy. An independent
split on each variable would create four cells, including an unnecessary
split among the high-autonomy companies.

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from structured_linear import MultivariateBinner

u, v = np.meshgrid(np.arange(1, 7), np.arange(1, 7))
accounts = pd.DataFrame({"turnover": u.ravel(), "autonomy": v.ravel()})
target = np.where(accounts.autonomy <= 2,
                  np.where(accounts.turnover <= 3, 9.0, 5.0), 1.0)

pipeline = make_pipeline(
    MultivariateBinner(max_bins=3, min_samples_leaf=4),
    OneHotEncoder(sparse_output=False),
    Ridge(),
).fit(accounts, target)

binner = pipeline[0]
print(binner.bin_table())
print(binner.transform(accounts.iloc[:5]))
```

| Bin | Autonomy | Turnover | Training rows | Mean target |
| --- | --- | --- | ---: | ---: |
| 0 | ≤ 2.5 | ≤ 3.5 | 6 | 9 |
| 1 | ≤ 2.5 | > 3.5 | 6 | 5 |
| 2 | > 2.5 | Any | 24 | 1 |

![Three numeric bins. The turnover split ends at the autonomy boundary.](numeric-bins.png)

The transformer fits a decision tree to at least two finite numeric
features. At each split, the gain is the parent impurity minus the
child impurities weighted by their shares of the parent. Regression uses
mean squared error. Binary classification uses Gini impurity $2p(1-p)$.
Two labels, including yes/no, select classification automatically.
Set `task="regression"` to treat two numeric outcomes as measurements.

- `max_bins` limits the number of leaves. `min_samples_leaf` requires a
  minimum count or fraction of training rows per child. A single bin is
  possible. A minimum count does not guarantee both classes in each bin.
- `bin_table()` gives exact conditions, counts, fractions and the training
  mean or event rate for `classes_[1]`. The tree compares float32 inputs
  with the stored thresholds. Equality goes left. Bin IDs are nominal.
  One-hot encoding gives each bin its own adjustment in a linear model.
- A short rule list can capture an interaction that two additive curves
  miss. Axis-aligned splits can be unstable when variables are correlated
  or data are sparse. Use smooth terms when the effect varies gradually.

## How to compare the approaches

Use the same development splits and refit the complete pipeline inside each
training fold, including imputation, pilots, maps and thresholds. Compare
per-variable maps, plain tuple grouping and weighted maps at the same group
count. Include shared effects and additive splines as references. To
isolate the contribution of a numeric interaction, keep the same baseline
predictors and compare adding one-hot joint bins with adding separate
one-dimensional bins. Use scikit-learn cross-validation for custom pipelines.

Check log loss, calibration and AUC for binary outcomes, or prediction
error for regression. Report support, the number of occupied bins, the
largest within-group gaps and stability across folds. Compare numeric
partitions by assigning the **same reference rows** to each tree.
Comparing leaf IDs alone is meaningless. Choose settings on development
data and evaluate the frozen choice once on untouched test rows.
