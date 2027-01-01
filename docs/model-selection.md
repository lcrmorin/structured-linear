# Model selection

Should six sectors share one curve or learn two? A second curve can
improve training fit even when it adds little predictive value. Use
[training criteria](#how-the-criteria-work) to measure that trade-off.
Choose predictive models on validation rows and reserve test rows for a
single evaluation of the locked choice.

[Try the simulation](#compare-three-structures) ·
[Compare across folds](#compare-across-folds) ·
[Read the BODACC conclusion](#conclusion) ·
[See the six time folds](#expanding-time-folds)

These tools are available in the [base installation](getting-started.md#installation) from version 0.5.0.

| Question | Tool | Rows |
| --- | --- | --- |
| Can I learn a more reproducible map? | [`ConsensusGroups`](pliable.md#consensus-grouping) or [`consensus_map`](groupers.md#combine-maps-into-a-consensus) | Training |
| Which model predicts well with stable groups? | [`cross_validate_models` or `select_by_cv`](#compare-across-folds) | Development folds |
| Why is a logistic refit unavailable? | [`separation_diagnostics`](#diagnose-separation) | Training |
| Is the extra flexibility worth the increase in parameter count? | `compare_information_criteria(models, X, y)` | Training |
| How much flexibility remains after shrinkage? | `effective_degrees_of_freedom(model, X, y)` | Training |
| Which fitted penalty predicts best? | [`path_table`](model-tools.md) or validation loss | Validation |
| How well does the final equation generalize? | [`compare_models` and `calibration_table`](evaluation.md) | Test |

## Compare three structures

In this simulation the outcome probability follows two different curves.
Each sector also has its own baseline. Train on 900 rows and set aside
300 each for validation and test. Run the Python blocks in order.

```python
import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
from structured_linear import (
    Pliable, Spline, compare_information_criteria,
    effective_degrees_of_freedom, information_criteria,
)

rng = np.random.default_rng(42)
x = rng.uniform(-2, 2, 1500)
sector = rng.integers(0, 6, len(x))
X = np.column_stack((x, sector))
eta = -1 + 0.1 * sector + 0.8 * (x**2 - 1) + np.where(sector < 3, x, -x)
y = rng.binomial(1, expit(eta))
Xt, yt = X[:900], y[:900]
Xv, yv = X[900:1200], y[900:1200]

def candidate(splines, groups):
    return Pliable(
        task="classification", category_feature=1, intercepts="category",
        intercept_penalty=1 / len(yt), alpha=0.005, max_iter=5000,
        splines=splines, slope_groups=groups,
    ).fit(Xt, yt)

models = {
    "linear": candidate(None, {}),
    "shared curve": candidate({0: Spline()}, {}),
    "two curves": candidate({0: Spline()}, {0: 2}),
}
rows = compare_information_criteria(models, Xt, yt)
for r in rows:
    print(r["model"], r["rank"], r["aic"], r["aicc"], r["bic"], r["delta_bic"])
```

The default method freezes each fitted map and spline basis, then estimates
the coefficients again without shrinkage **for the report only**. All three
original models retain their penalized coefficients and predictions.

| Structure | Rank | AIC | AICc | BIC | ΔBIC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 7 | 1154.7 | 1154.8 | 1188.3 | 202.5 |
| Shared curve | 12 | 1076.3 | 1076.6 | 1133.9 | 148.1 |
| Two curves | 18 | 899.3 | 900.1 | 985.8 | 0.0 |

Lower values are better within each column. Each delta subtracts the
lowest available value of that criterion. Compare the same outcome, rows
and likelihood throughout. AIC and BIC use different penalties, so
comparing an AIC value to a BIC value has no useful interpretation.

### Count the spline terms

Six sector intercepts span six directions including the overall baseline.
With five distinct knots, [`Spline`](pliable.md#group-a-whole-spline)
provides six centered basis columns and a shared missing-value indicator.
The indicator is always zero here. One curve adds six estimable directions
and two curves add twelve. A constant, duplicate or unsupported column
cannot add another direction.

For $h$ baseline levels, $b_j$ basis columns for variable $j$, $g_j$ slope
groups and $m$ shared missing indicators, the nominal width and the
estimable dimension are

$$
p = h + \sum_j b_j g_j + m,
\qquad r = \operatorname{rank}(D) \le p.
$$

Here $D$ is the design after applying the maps. A linear term has $b_j=1$.
For the two-curve simulation $p=6+6\times2+1=19$ and $r=18$.
The group count alone would miss most of the model's complexity.

### Inspect the fitted penalty

```python
model = models["two curves"]
structure = information_criteria(model, Xt, yt)
local = model.information_criteria(Xt, yt, method="fitted")
print(structure["rank"], local["effective_df"], local["aic_edf"])
print(effective_degrees_of_freedom(model, Xt, yt))
```

The two-curve structure has rank 18. Its penalized estimate uses about
13.25 effective degrees of freedom in this example. The local calculation
uses the actual fitted logits and the curvature of the active penalty.
Its `aic_edf` is an approximation. Compare that field only with the
same field from other fitted models.

### Compare across folds

A good fit on the training rows can hide an unstable partition. Start with
the **900 simulated training rows** and five stratified folds. In each
fold the helper clones every candidate, learns the maps and spline knots
on 720 rows and scores the same 180 held-out rows. It never refits
a final model. The separate validation and test samples stay out.

```python
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from structured_linear import ConsensusGroups, cross_validate_models, select_by_cv

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
templates = {
    name: clone(model).set_params(intercept_penalty=1 / 720)
    for name, model in models.items()
}
templates["consensus"] = clone(templates["two curves"]).set_params(
    slope_groups={0: ConsensusGroups(2, n_resamples=10, random_state=18)}
)

result = cross_validate_models(templates, Xt, yt, cv=cv)
oof = result["oof"]
for row in result["summary"]:
    print(row["model"], row["loss"], row["effective_df"], row["stability"])
```

With a single grouping fit per fold, log loss was **0.500** for two
curves, **0.600** for a shared curve and **0.642** for a linear slope.
Inspect how often each pair of sectors shares a curve. Numeric group IDs
can change between fits without changing the partition.

```python
two = [row for row in result["folds"] if row["model"] == "two curves"]
same_group = [row["maps"][0][0] == row["maps"][0][1] for row in two]
gaps = {
    (row["fold"], row["model"]): row["loss"] for row in result["folds"]
}
loss_gaps = [
    gaps[f, "two curves"] - gaps[f, "shared curve"] for f in range(1, 6)
]
print(loss_gaps, np.mean(same_group))
```

Two curves improved log loss in every fold. Sectors 0 and 1 shared a
curve in all five fits. To compare shapes, evaluate the curves on a
common grid within the observed ranges. The knots can move between folds,
so averaging individual spline coefficients can misrepresent the effect.

### Choose by loss, stability and complexity

`cross_validate_models` minimizes per-observation log loss for binary
classification or mean squared error for regression. With $n_f$ assessed
rows in fold $f$, the loss for model $m$ is

$$
L_m = \frac{\sum_f n_f L_{m,f}}{\sum_f n_f}.
$$

You can also require stability or accept a small loss increase in exchange
for a simpler model. The following **illustrative** rule reuses the saved
fold records. Specify your rule before looking at held-out scores.

```python
choice = select_by_cv(
    result["folds"], loss_tolerance=0.001, min_stability=0.5
)
print(choice["loss_winner"], choice["selected"])
for row in choice["summary"]:
    print(row["model"], row["eligible"], row["shortlisted"], row["by_feature"])
```

1. Exclude candidates that report a convergence failure in any fold.
   This includes a scikit-learn `ConvergenceWarning` from a local model
   inside `GroupedModel`. The lowest remaining loss defines `loss_winner`.
2. For each learned partition, compare each pair of folds on their common
   categories using the adjusted Rand index (ARI). Average over comparable
   pairs for each feature, then over features. An ARI of 1 means identical
   partitions, 0 corresponds to chance agreement and negative values are
   possible. With `min_stability` set, exclude unstable or unmeasurable
   learned partitions. Shared effects and fixed maps are exempt.
3. Among eligible models within the **absolute** loss tolerance of the best
   eligible model, choose the smallest median effective degrees of freedom
   (EDF). If any shortlisted candidate lacks EDF in a fold, choose by loss
   alone. Ties use lower loss and then input order. With no eligible model,
   `selected` is `None`.

A feature needs at least two common categories for a fold pair to count.
Check `comparisons`, `min_common` and `max_common` in `by_feature`.
Little overlap or trivial partitions can make ARI misleading. Stability
here measures the **maps**, even when a penalty shrinks their fitted
curves together. For a [resampling check](group-diagnostics.md), compare
the maps on repeated training samples separately.

**Custom splits.** Pass a scikit-learn splitter or an iterable of
`(train_indices, assessment_indices)` pairs. Each row may be assessed once.
Rows used only for training have `NaN` out-of-fold predictions. For
repeated firms, supply `groups=company_ids` and use a splitter that keeps
each firm on one side of each split. For time folds, build the indices
with the correct outcome maturity gap. An ordinary time ordering alone
may still leak outcomes. Fit all preprocessing on the training side.

**Custom pipelines.** When preprocessing, pool membership or penalties
depend on fold size, call `select_by_cv` with one record per candidate
and fold. Provide `model`, `fold`, `n` and mean `loss`. Include
`converged`, `effective_df` and `maps={feature: category_map}` when
available. Omit pooled placeholders from the maps. The helper checks
sizes and matching folds. You must ensure identical assessment rows and
loss definitions. Use `compute_edf=False` in `cross_validate_models`
for models without supported EDF, such as independent tree models.

Compare AIC, AICc and BIC **within** a fold on identical training rows.
Summarize differences or wins across complete folds. Summing raw criteria
over overlapping windows counts observations repeatedly. If tuning
penalties or group counts, make those choices in
[inner folds](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
and reserve each outer assessment for scoring. Refit the locked
specification on the intended development rows to produce one map and
equation.

### Lock the predictive choice

For continuity with the original three-model simulation, use the three
original models for this separate validation exercise. The consensus
candidate above illustrates development-fold selection only.

```python
scores = {
    name: log_loss(yv, fit.predict_proba(Xv)[:, 1])
    for name, fit in models.items() if fit.converged_
}
winner = min(scores, key=scores.get)
p = models[winner].predict_proba(X[1200:])[:, 1]
print(winner, log_loss(y[1200:], p), roc_auc_score(y[1200:], p))
```

Here validation log loss also favors two curves. The locked predictor has
test log loss about 0.536 and AUC about 0.790. When criteria disagree with
validation, follow the decision rule chosen before seeing test results.

## How the criteria work

Let $n$ count independent training rows. Write $\ell$ for maximized log
likelihood, $r$ for the estimable coefficient rank and $k$ for the number
of likelihood parameters. The intercept is included in $r$ when fitted.

For Gaussian regression with one unknown common variance, use
$\widehat\sigma^2=\mathrm{RSS}/n$ and count the variance once.

$$
\ell=-\frac n2\left[\log(2\pi)+1+\log(\mathrm{RSS}/n)\right],
\qquad k=r+1.
$$

For binary logistic regression, code the second fitted class as one.
With $\eta_i$ the log odds, the Bernoulli likelihood has no extra scale
parameter.

$$
\ell = \sum_{i=1}^n \left[y_i\eta_i-\log(1+\exp(\eta_i))\right],
\qquad k=r.
$$

AIC charges two units per parameter. BIC charges $\log n$ per parameter.
AICc adds a correction that grows as the sample size approaches the
parameter count.

$$
\begin{aligned}
\mathrm{AIC} &= -2\ell + 2k,\\
\mathrm{AICc} &= \mathrm{AIC}+\frac{2k(k+1)}{n-k-1},\\
\mathrm{BIC} &= -2\ell + k\log n.
\end{aligned}
$$

The correction requires $n>k+1$. Its small-sample justification is
strongest for normal linear regression. For Bernoulli fits the package
labels this formula as approximate. With rare outcomes, a large row count
can still conceal levels with few or no events.

### What the refit holds fixed

| Family | Terms in the conditional refit |
| --- | --- |
| `Pliable` | All specified numeric interactions or all slopes and bases allowed by the fixed maps, including coefficients shrunk to zero. Missing indicators stay shared. |
| `CategoryFusion` | One copy of the fused block per fitted cluster. Coefficients outside that block remain category-specific. |
| `FusedScorecard` | An intercept and the selected adjacent score jumps. |
| `DataSharedLasso` | An intercept, active shared terms and active segment adjustments. |
| `GroupedModel` | Independent linear, ridge or logistic equations. Gaussian fits share one variance. Pooled fallback training rows, class weights and positivity constraints are unsupported. |

For example, with $C$ categories, $K$ clusters and $d$ predictors,
the three [fusion modes](category-fusion.md) have nominal widths

$$
p_{\rm full}=K(d+1),\qquad
p_{\rm slopes}=C+Kd,\qquad
p_{\rm intercepts}=K+Cd.
$$

These counts impose the equalities in the chosen partition before
measuring rank. The general principle is to write a fixed linear
constraint as $R\beta=0$. If $N$ spans the null space of $R$, the free
design is $D=XN$. The tools build the equivalent columns for the supported
models. They do not accept arbitrary external constraints.

AIC and BIC here are **conditional on the selected structure**. A map
learned from outcomes, a chosen active set or a search over knots and
penalties can add optimism that these counts omit. Two Pliable penalties
with identical maps and basis columns give identical refit criteria.
Use validation loss to tune the penalties. The [Gaussian grouper](groupers.md)
has its own BIC along the merge path. That score describes its pilot
equations and omits constants common to the path.

## Effective degrees of freedom

Use `method="fitted"` to keep the penalty and its actual predictions.
Let $A$ be the design on the active coordinates. Let $W=I$ for Gaussian
loss or $W_{ii}=\hat p_i(1-\hat p_i)$ for logistic loss. For $P$ the
penalty Hessian on those coordinates in **sum-loss units**, compute

$$
G=A^\top W A,\qquad
\widehat{\mathrm{df}}=\operatorname{tr}\!\left[(G+P)^+G\right].
$$

The superscript $+$ denotes the Moore–Penrose inverse. The calculation
uses small cross-products and never builds an $n\times n$ hat matrix.
For a fixed active set, an absolute-value penalty is locally linear.
Its curvature vanishes and the trace reduces to active rank. A quadratic
penalty on category offsets contributes $n\lambda$ to each penalized
diagonal entry when the loss is averaged over rows. The common intercept
stays free.

For a nonzero vector $v$ a term $\lambda\lVert v\rVert_2$ in a mean-loss
objective contributes

$$
P_v = \frac{n\lambda}{\lVert v\rVert_2}
\left(I-\frac{vv^\top}{\lVert v\rVert_2^2}\right).
$$

Pliable sums these contributions for the active nested blocks.
Category fusion applies them to differences between distinct clusters,
including the multiplicity of category pairs. If a reporting tolerance
groups materially different equations, the fitted trace is withheld.
Independent ridge or ordinary L2 logistic fits use their own penalty
scaling. Local logistic fits with L1, elastic net, `liblinear` or a
multinomial parameterization do not have a supported trace here.

The trace describes local sensitivity with maps, tuning and active
directions held fixed. It can be unstable when terms enter or leave
the model. The reported approximation uses the original fit's
unpenalized log likelihood $\ell_{\rm fit}$.

$$
\mathrm{AIC}_{\rm EDF}=-2\ell_{\rm fit}
  +2\left(\widehat{\mathrm{df}}+\mathbf{1}_{\rm Gaussian}\right).
$$

The package leaves classical `aic`, `aicc` and `bic` empty in this mode.
There is no general justification for substituting a fractional trace
in all three formulas.

## Read the report

| Field | Interpretation |
| --- | --- |
| `n_obs`, `family`, `method` | Training size, `gaussian` or `bernoulli`, and which calculation was run. |
| `nominal_params`, `rank` | Design width before removing aliases and its numerical rank. A fitted report uses the local parameterization, which can include redundant common and deviation terms. |
| `active_count` | Active coordinates before rank reduction, including free intercepts and modifiers. May be unavailable. |
| `effective_df`, `n_params` | Mean degrees of freedom and likelihood parameter count. Only the refit uses `n_params`. |
| `log_likelihood`, `deviance` | Total log likelihood without penalty, and RSS for Gaussian or $-2\ell$ for Bernoulli. |
| `aic`, `aicc`, `bic`, `aic_edf` | Available criteria. The comparison helper also returns `model` and each `delta_` field in input order. |
| `status`, `warnings` | Check for `unavailable` and read the reasons before ranking candidates. Individual fields can also be `None`. |

Supply the original unweighted CPU training rows in the same order with
the same columns and outcomes. The package checks training size, matching
pandas indexes where supplied, and relevant label or category support.
It does not retain rows or authenticate their identity. Refit older
models or models whose settings changed. Dense diagnostics limit both
$n p$ and $p^2$ to 60 million entries each. For large designs, memory
for the factorization can exceed the design itself.

A failed original solver, zero Gaussian residual variance or an unstable
logistic maximum prevents a valid comparison. A level containing only one
class can separate even if its penalized logits look finite. Check training
support first. Consider a prespecified rule for pooling small levels or
use validation with the regularized model. Never use test outcomes to
decide which levels to merge.

## Diagnose separation

A penalty can keep a separating coefficient finite. For example, ridge
shrinkage on category intercepts can stabilize an otherwise unbounded
logistic fit. If a separating direction remains **unpenalized**, even the
penalized objective has no finite optimum. In that case the fitted
diagnostic withholds EDF and `aic_edf`. An unpenalized refit can fail
even when the fitted diagnostic is available.

A finite penalized prediction can coexist with an infinite maximum-likelihood
coefficient. Consider a missing-value flag observed in just six rows, all
without an event. Decreasing its coefficient improves the likelihood on
those six rows while leaving the others unchanged.

```python
from structured_linear import separation_diagnostics

X_flag = np.column_stack((np.arange(30) < 6, np.arange(30) % 3))
y_flag = np.array(["no"] * 6 + ["no", "yes"] * 12)
flag_fit = Pliable(
    category_feature=1, slope_groups={}, intercepts="category",
    intercept_penalty=0.01, alpha=0.02,
).fit(X_flag, y_flag)

diagnosis = separation_diagnostics(flag_fit, X_flag, y_flag)
print(diagnosis["status"], diagnosis["positive_label"])
for term in diagnosis["terms"]:
    print(term["term"], term["direction"], term["support"], term["events"])
```

This example reports `quasi`, a negative direction, six rows off the
boundary and zero events. The positive class is `classes_[1]`. For a
spline, named columns include its shared missingness flag. For a routed
slope, the name identifies the group.

Let $D$ be the conditional design and $z_i = (2y_i-1)D_i v$ the signed
margin in direction $v$. A direction with $z_i>0$ for every row gives
**complete separation**. A direction with $z_i\geq 0$ for every row,
some positive margins and some ties also rules out a finite optimum.
The diagnostic reports `quasi` for a tied separator when it cannot find
a strict one. Read its warnings if strict separation remains unresolved.
A positive vector of weights balancing the signed columns certifies
`overlap`. A bounded numerical search can also return `inconclusive`.

`terms` lists individual separating columns, their thresholds and support.
A combination of columns can separate even with an empty list. Use the
original unweighted binary training rows, as for the conditional refit.
The diagnostic leaves the fitted model and its predictions unchanged.
Report unavailable criteria as missing. If pooling or changing a missingness
policy, specify that rule on development data and rerun **all** matched
candidates before comparing them.

## BODACC first filings

**Fully grouped curves had the lowest validation loss, by a small margin.**
AIC and AICc favored the same structure. BIC favored shared curves.

This retrospective comparison used the first eligible filing per company
in the April 2025 split of the private French accounts panel (v5). The outcome was a recorded judicial
reorganization or liquidation opening within 12 months. A zero meant
covered follow-up with no qualifying opening identified. Unresolved
windows were excluded.

The [earlier comparison](benchmark.md#french-corporate-insolvency-bodacc)
kept 20 sector levels. Section O had nine training firms and no openings.
Its unconstrained intercept can tend to minus infinity. To make
likelihood comparisons feasible, this sensitivity pooled the levels
with fewer than 1,000 training firms (B, E, O and unknown) into one
level with 1,972 firms and 11 openings. This produced **17 intercepts**
and the same 17 starting levels for learning slope groups. No firms
were dropped by this rule.

Each penalized `Pliable` model used turnover, liquidity, EBE margin and
financial autonomy. Linear used one slope per variable. Shared used one
cubic spline per variable. Selective gave turnover and financial autonomy
three curves each. Fully grouped gave each variable three curves. Each
map covered all six basis columns of that variable. Three missing-value
flags added independent columns. Group maps and bases were learned on
training rows alone.

### Training criteria

The training set contained 281,250 companies and 2,970 openings. Compare
rank and fitted EDF to see how much flexibility remained after
shrinkage. AIC, AICc and BIC use the unpenalized conditional
refits. The final column uses the penalized equations and local trace.

| Equation | Rank | Fitted EDF | AIC | AICc | BIC | EDF-based AIC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | 24 | 22.50 | 31538.88 | 31538.89 | 31792.01 | 31545.36 |
| Shared | 44 | 37.50 | 29999.88 | 29999.89 | 30463.95 | 30023.74 |
| Selective | 68 | 38.51 | 29883.54 | 29883.58 | 30600.74 | 30006.45 |
| Fully grouped | 92 | 61.05 | 29850.15 | 29850.21 | 30820.47 | 29882.55 |

![Selective grouping adds 24 directions to the shared refit but about one effective degree of freedom to the penalized fit. Fully grouped curves have rank 92 and about 61 effective degrees of freedom.](bodacc-model-complexity.png)

Why do the criteria disagree? Relative to shared curves, fully grouped
curves improved twice the log likelihood by 245.73. AIC charged 96 for
the 48 extra directions. BIC charged about 602. The larger penalty
outweighed the gain. Selective grouping added 24 directions to the
shared refit, but only about one effective degree of freedom after
shrinkage, partly because it used a stronger penalty.

The first calculation withheld the fully grouped criteria when an
extremely confident prediction rounded a likelihood derivative to zero.
A training-only check with the same maps ruled out separation on that
design. The corrected calculation checks for positive weights balancing
the signed design before reporting a finite maximum. This check used
training rows alone and left the selected predictor unchanged.

### Validation and test

The four penalized fits all converged. The penalty was fixed at
0.00005 for linear, shared and fully grouped, and 0.0002 for selective.
The spline penalties came from earlier validation choices. Each model
used an intercept penalty of $1/n$ and an L1 ratio of 0.5. We recorded
the validation log-loss winner and all four equations **before** reading
test outcomes. The roles had no overlapping companies.

| Equation | Validation log loss | Test log loss | Test AUC | Test offset | Test slope |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 0.056670 | 0.035756 | 0.74456 | −0.326 | 1.041 |
| Shared | 0.054200 | 0.034209 | 0.78885 | −0.314 | 1.021 |
| Selective | 0.054184 | 0.034208 | 0.78904 | −0.314 | 1.046 |
| Fully grouped | 0.054154 | 0.034160 | 0.78923 | −0.302 | 0.995 |

Validation had 70,536 companies and 761 openings. Test had 219,402
companies and 1,350 openings. Fully grouped curves improved test AUC
by 0.00038 over shared curves. The larger gain came from introducing
shared splines in place of linear slopes. The [calibration slope](evaluation.md#inspect-predicted-probabilities)
of 0.995 was close to one, yet the selected model predicted an average
opening rate of **0.827%** against **0.615%** recorded. The negative
offset measures that overprediction. No recalibration was applied.

The test period had been examined in earlier studies. The small
differences here do not establish that grouping improves future
predictions. Historical predictor availability and independent checks
of screened negatives are still pending. The chart can be regenerated
from the table with `python benchmarks/plot_documentation.py`.

### Conclusion

**Use shared splines with NAF intercepts as the baseline.** The fully
grouped model won the prespecified validation comparison. Its test AUC
gain over shared curves was 0.00038, compared with 0.04429 from replacing
linear slopes with shared curves. Shared curves used about 38 effective
degrees of freedom and fully grouped curves used 61. The small grouping gain did not persist across
the six time folds below. Check calibration separately for each cohort.

<a id="would-grouping-hold-up-over-time"></a>

### Expanding time folds

The earlier validation comparison asked which model to take to one later
cohort. This second check asks whether a **repeatedly learned sector map**
is more reliable as information accumulates. It uses only the original
training role. No designated validation or test companies enter these
six folds. The penalties were inherited from the earlier work, which had
already used validation.

For each month from July through December 2023, train on earlier companies
whose 12-month follow-up **and 90-day publication grace** ended before the
first of the month. These were the six months with at least 50,000 mature
earlier first filings. Training grew from 50,820 to 142,229 companies.
The assessment months are disjoint and contain **31,747 companies with
438 recorded openings (1.380%)**. The training windows overlap.

Each fold learns the clipping bounds, imputation values, spline knots and
sector maps again. All candidates use the same NAF intercepts within a
fold. Pool sections with fewer than 1,000 training firms or just one
observed class. The latter rule additionally pooled section D in October
and November. No companies were removed by pooling.

- **Two varying variables** means three curves each for turnover and
  financial autonomy. Liquidity and EBE margin retain one curve each.
- **Four varying variables** gives each variable three curves, with
  independently learned memberships.
- The [consensus alternatives](pliable.md#consensus-grouping) combine
  20 training partitions per fold (seed 510). Each draw preserves the
  sector counts. The direct and consensus versions use the same number
  of curves, knots and penalty. The intercept penalty is $1/n_{\rm train}$.
  The two-variable models use $\alpha=0.0002$ and the others $\alpha=0.00005$.

### What the six models predicted

| Model | AUC | Log loss | Mean risk | Offset | Slope | Median EDF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | 0.67898 | 0.071261 | 0.922% | +0.410 | 0.874 | 19.97 |
| Shared splines | 0.74314 | 0.068049 | 0.979% | +0.353 | 0.891 | 34.44 |
| Two varying, single pass | 0.73870 | 0.068331 | 0.978% | +0.353 | 0.879 | 38.65 |
| Four varying, single pass | 0.73319 | 0.068843 | 0.984% | +0.349 | 0.781 | 59.40 |
| Two varying, consensus | 0.73681 | 0.068382 | 0.979% | +0.353 | 0.877 | 38.53 |
| Four varying, consensus | 0.73294 | 0.068831 | 0.985% | +0.347 | 0.786 | 58.22 |

Each assessment company contributes one prediction. AUC is pooled across
months. The offset is measured in log odds at a fixed slope of one.
The calibration slope comes from a separate logistic fit with a free
intercept. EDF is the median across training windows.

**Shared splines with NAF intercepts had the lowest combined log loss
and highest AUC.** They also won the stability and complexity rule.
All 36 fits converged. The scores of the original four models matched
their previous predictions in every month.

All six models underestimated the recorded rate in every month. For
Shared, the difference was about 0.40 percentage points overall. This
is the opposite direction to the later test cohort above. Check the mean predicted risk on new cohorts before
choosing a calibration adjustment.

### Did consensus stabilize the groups?

![Monthly change in log loss and agreement between monthly NAF maps for each variable.](bodacc-consensus.png)

The loss changes below subtract the corresponding single-pass model.
Negative values favor consensus. The chart scales the differences by
1,000 for readability.

| Month | Two varying variables | Four varying variables |
| --- | ---: | ---: |
| July | +0.0006666 | +0.0005953 |
| August | +0.0000805 | -0.0001491 |
| September | -0.0001216 | -0.0001557 |
| October | -0.0001244 | +0.0003152 |
| November | -0.0000153 | -0.0000972 |
| December | -0.0001672 | -0.0005413 |

The adjusted Rand index compares each of 15 month pairs, restricting the
comparison to sections represented individually in both months. Exclude
the pooled level. The same turnover and financial autonomy memberships
apply in both varying-curve designs for a given grouping method.

| Variable | Single pass | Consensus |
| --- | ---: | ---: |
| Turnover | 0.143 | 0.205 |
| Liquidity | 0.185 | 0.194 |
| EBE margin | 0.322 | 0.222 |
| Financial autonomy | 0.242 | 0.324 |

The two-variable consensus increased mean ARI from **0.193 to 0.264**.
It beat the single-pass model in four of six months. July's loss increase
outweighed the later gains, leaving combined log loss 0.000051 higher.
The four-variable consensus increased mean ARI from **0.223 to 0.236**.
It also won four months. Combined loss improved by just 0.000013 and AUC
fell by 0.00025. EBE margin became less stable.

With the illustrative 0.25 minimum mean ARI, only the two-variable
consensus passed among the grouped models. Its loss was 0.000333 above
Shared, outside the 0.0001 allowance. Shared also won without the filter.
The fitted complexity tiebreaker was unnecessary.

### Which diagnostics agreed?

Use the [separation check](#diagnose-separation) on the training design.
The financial autonomy missingness flag covered 16, 27, 31 and 42 firms
in the first four windows. None had a recorded opening. This common
one-class flag rules out a finite unpenalized maximum for every candidate
in those windows. The last two windows had one opening each among 55 and
62 such firms.

The diagnostic identified quasi-separation in all 24 early fits.
In October it also flagged an autonomy spline term in both single-pass
grouped designs. Its nonzero contribution covered 665 training rows,
none with an opening. The last 12 fits had overlap and finite refits.

AIC and approximate AICc favored four varying curves in both complete
months, with single-pass grouping in November and consensus in December.
BIC favored Shared in both. The later loss winner was Shared in November
and four-variable consensus in December. Local EDF-based AIC favored
single-pass grouping of all four variables in every month, yet that model had
the best later loss only in July.

The selection rule was specified for this rerun after seeing the original
four models. The 0.25 stability cutoff and 0.0001 loss tolerance illustrate
a decision rule. They are not package defaults. Using the same six months
for selection makes this a development comparison. An independently
reserved period and verified historical input availability would be needed
to assess future performance.

## Further reading

- [Likelihood comparisons in R](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/AIC.html) explains why models need comparable maximized likelihoods.
- [Hurvich and Tsai (1989)](https://doi.org/10.1093/biomet/76.2.297) develop the small-sample correction.
- [Vaiter et al.](https://arxiv.org/abs/1212.6478) study degrees of freedom for the group lasso. [Tibshirani](https://arxiv.org/abs/1402.1920) discusses the cost of model search.
- [Detecting separation](https://search.r-project.org/CRAN/refmans/detectseparation/html/detect_separation.html) describes when binary likelihood estimates can diverge.
