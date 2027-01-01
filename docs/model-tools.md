# Inspect models and penalty paths

A validation score tells you which penalty performed best on those
rows. A path also shows which groups were available to choose from.
Keep every fitted candidate until you have checked both questions.

## Choose a tool

| Fit | What to inspect | How |
| --- | --- | --- |
| Supervised grouper | Members, training counts, costs, stability | `category_table()`, `merge_table()`, `stability_report()` |
| FixedGrouper | Supplied IDs and counts, including unused labels | `category_table()` |
| GroupedModel | Independent equations and pooled fallbacks | `group_table()`, `performance_table()`, `effect_table()` for single linear equations |
| Numeric Pliable | Main effects, modifier interactions and solver status | `summary()`, `plot_coefficients()` |
| Categorical Pliable | Category equations, observed ranges and map stability | `formula()`, `plot_effect()`, `group_table()`, `performance_table()`, `stability_report()` |
| FusedScorecard | Ordered levels and fitted effects | `score_table()` |
| DataSharedLasso | Shared slopes, deviations and their totals | `effect_table()` |
| CategoryFusion | Estimated equations and memberships at each penalty | `effect_table()`, `path_table()` |

The five model entry points expose `summary()` and `plot_coefficients()`.
The four penalty families also expose `fit_path()`. These methods work
with an explicit task or automatic detection. Plots return Matplotlib
axes and accept `ax=` so several plots can share a figure. Install the
[plotting extra](getting-started.md#plotting-and-dataframes) for charts.

## Measure complexity on training rows

[Model selection](model-selection.md) compares structures, including
splines and fused coefficients. Use the original training rows with
`information_criteria()` for an unpenalized refit that holds the structure
fixed. With maximized log likelihood $\ell$, $k$ estimated parameters and
$n$ observations, the two penalties differ by $(\log n-2)k$.

$$
\mathrm{AIC}=-2\ell+2k,\qquad
\mathrm{BIC}=-2\ell+k\log n.
$$

Use `method="fitted"` to estimate the local effective degrees of freedom
of the penalized equation. The [worked example](model-selection.md#compare-three-structures)
shows how to read AICc and compare grouped curves.
[Compare across folds](model-selection.md#compare-across-folds) to check
whether the same structures win when the training rows change.

## Select and diagnose models

- [Learn a consensus map](pliable.md#consensus-grouping) from repeated
  within-category samples, or [combine existing training maps](groupers.md#combine-maps-into-a-consensus).
- [Compare development folds](model-selection.md#compare-across-folds)
  with `cross_validate_models`. For custom fitting loops,
  `select_by_cv` combines matched losses, partition stability and complexity.
- [Diagnose separation](model-selection.md#diagnose-separation) with
  `separation_diagnostics` on the binary training design before interpreting
  missing AIC, AICc or BIC values.

## Did the pair ever appear?

This small regression example gives A and B similar equations and C a
different one. We ask whether the path contains the exact pair A and B.
A larger group containing C would fail that check.

```python
from structured_linear import CategoryFusion, path_table, plot_groups

def sample(values):
    X = [[x, s] for s in ("A", "B", "C") for x in values]
    y = [2*x + (s == "B") * 0.1 if s != "C" else 3 - x for x, s in X]
    return X, y

Xt, yt = sample([-2, -1, 0, 1, 2])
Xv, yv = sample([-1.5, -0.5, 0.5, 1.5])
template = CategoryFusion(task="regression", fusion_mode="full")
fits = template.fit_path(Xt, yt, alphas=[0.0001, 0.05, 0.5, 5.0])
rows = path_table(fits, Xv, yv)
for row in rows:
    ids = row["memberships"]
    exact_pair = ids["A"] == ids["B"] != ids["C"]
    print(row["alpha"], exact_pair, row["validation_loss"],
          row["convergence"]["converged"])

eligible = [i for i, r in enumerate(rows) if r["convergence"]["converged"]]
if not eligible:
    raise RuntimeError("No fit converged")
selected = min(eligible, key=lambda i: rows[i]["validation_loss"])
model = fits[selected]
print(model.summary())
print(rows[selected]["coefficients"])
```

In this example, the exact pair appears at `alpha=0.05` and `0.5`.
Validation selects `0.0001`, which keeps three separate equations. The
two slopes match in the simulated data but the intercepts differ by
0.1. Full fusion removes that difference. Try `fusion_mode="slopes"`
to allow each category to keep its intercept.

The pair check is a diagnostic on a known simulation. If no converged candidate contains the pair, changing the
selection rule alone cannot recover it. If the pair occurs away from the
selected penalty, compare the validation losses before interpreting the
difference. Keep independent test outcomes out of these decisions.

### Compare partitions on this path

The validation winner above remains unchanged. This separate calculation
uses only the training sample. It ranks the partitions represented on
the path. If several penalties give the same partition, they have the
same conditional refit. Exact Gaussian fits have zero residual variance
and no finite maximized likelihood.

```python
from structured_linear import compare_information_criteria

candidates = {f"alpha={fit.alpha}": fit for fit in fits}
reports = compare_information_criteria(candidates, Xt, yt)
for report in reports:
    print(report["model"], report["rank"], report["delta_bic"], report["status"])
```

## Read the records

`fit_path(model, X, y, alphas)` and `model.fit_path(X, y, alphas)` fit
independent clones on training rows and leave the template unchanged.
Order and repeated penalties are preserved. Preprocessing outside the
estimator must also be learned on training rows. For a scorecard that
specifically needs warm starts, the separate `path_alphas` setting runs
a descending path inside one fit.

| Field | Interpretation |
| --- | --- |
| `settings` | Constructor settings of the concrete candidate. May include Python objects such as spline specifications. |
| `validation_loss` | Binary log loss or regression mean squared error. Omitted if no validation inputs are supplied. |
| `convergence` | Solver status, iterations, tolerance, budget and stop reason. Pliable also reports its objective and optimality measure. |
| `complexity` | Fitted counts such as groups, nonzero interaction terms or adjacent constant bands. These counts describe the structure and do not estimate degrees of freedom. |
| `memberships` | Category-to-cluster map for fusion, predictor maps or a category map for categorical Pliable, otherwise an empty dictionary. |
| `coefficients` | Records with a scope, feature and coefficient. An intercept has `feature=None`. Scope identifies a category, segment or bin when applicable. |
| `bands` | For a scorecard, the full fitted bin table. |

`path_table` includes returned fits that missed tolerance. Invalid inputs
and fit errors raise immediately. Inspect scaling and category support
before increasing an iteration budget. A generic independent model may
have no solver diagnostics, in which case `summary()["convergence"]` is
`None`. Do not treat this as a successful convergence check.

## Plot the result

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(9, 3))
plot_groups(model, ax=axes[0])
model.plot_coefficients(feature="intercept", ax=axes[1])
plt.show()
```

Fusion bars count member categories. For groupers, independent models
and categorical Pliable, bars count training rows. For a learned
predictor map, `plot_groups(model, by="turnover", kind="cost")` shows the
merge costs when available. Grey bars indicate merges beyond the chosen
partition. Fixed maps and fusion have no greedy merge costs.

For logistic models, coefficients are on the log-odds scale. A spline
coefficient weights a basis function. Use [the curve plot](pliable.md#inspect-a-fitted-equation)
to read the effect in the predictor's original units.

Continue with [training support and stability](group-diagnostics.md),
[matched evaluation](evaluation.md), or the [three-model example](sector-workflow.md).
