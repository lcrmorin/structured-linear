# Which accounting curves vary by sector?

Should a company's turnover carry the same weight in every industry
when estimating the chance of judicial reorganization or liquidation
within 12 months?

**Start with shared curves and a separate intercept for each sector.**
On the test sample of 219,402 French companies, this model had the highest
AUC and lowest log loss. Sector groups changed the estimated effect of
turnover, with little change in overall performance. All three models
overestimated the opening rate.

This [retrospective comparison](benchmark.md#french-corporate-insolvency-bodacc)
used a development build of `Pliable` with spline columns prepared
before fitting. The [Python example](#fit-the-selective-model-in-python)
shows the current integrated `Spline` interface for the same design.

For a sensitivity that pools small levels, see
[model selection on BODACC](model-selection.md#bodacc-first-filings).
That comparison estimates how much flexibility remains after shrinkage.
The [six-month comparison](model-selection.md#expanding-time-folds)
checks whether consensus grouping makes the sector maps more stable.

## Three ways to share curves

Each `Pliable` model uses the same four accounting variables. Every
industry section in the French activity classification (NAF) has its own
baseline. What changes is how many curves the sectors share.

| Model | Curves by sector | Total curves | Test AUC | Test log loss | Test Brier score |
| --- | --- | ---: | ---: | ---: | ---: |
| Shared | One per variable across all sectors | 4 | 0.78885 | 0.034209 | 0.006068 |
| Selective | Three each for turnover and financial autonomy, one each for liquidity and EBE margin | 8 | 0.78743 | 0.034263 | 0.006070 |
| Fully grouped | Three per variable, with separate groups for each | 12 | 0.78674 | 0.034263 | 0.006073 |

The selective model gained a little on validation and lost that advantage
on test. Compared with shared curves, its test AUC changed by −0.00142
(paired 95% interval −0.00361 to +0.00077) and its log loss by +0.000054
(−0.000012 to +0.000120). Both intervals include zero. They treat the
fitted models as fixed.

## Which sectors share a curve?

The selective model puts construction (F) and real estate (L) together
for turnover. For financial autonomy they split, with construction joining
transport (H) in G2 and real estate in G1. The two maps produce eight
combinations. [See the crossed map](group-diagnostics.md#crossed-groups).
Group labels apply within each variable.

| Variable | Group | NAF sections | Training companies | Openings |
| --- | --- | --- | ---: | ---: |
| Turnover | G1 | B, F, H, J, L, N, S, UNKNOWN | 97,472 | 1,220 |
| Turnover | G2 | C, D, E, G, M, O, P, Q | 114,293 | 1,176 |
| Turnover | G3 | A, I, K, R | 69,485 | 574 |
| Financial autonomy | G1 | B, E, J, L, UNKNOWN | 31,823 | 188 |
| Financial autonomy | G2 | F, H, K, M, Q | 126,755 | 1,237 |
| Financial autonomy | G3 | A, C, D, G, I, N, O, P, R, S | 122,672 | 1,545 |

At **€500,000 turnover**, relative to the training median of €157,581,
the selective model estimates 13% higher odds of an opening for G1,
19% lower odds for G2 and 22% lower odds for G3. The shared model
estimates a 6% decline for every sector. These comparisons hold the
other accounting variables and sector fixed.

![Fitted effects for the selective model on the left and fully grouped model on the right. Dashed lines show the shared model.](sector-spline-curves.png)

**Financial autonomy** separates the groups most above the median. At
70 versus 34.1, the fitted odds ratio is 0.65 for G2 and 0.98 for G3.
The selective model’s liquidity and operating surplus (EBE) margin curves
track the shared curves closely across typical values.

## From sector to probability

Let $c$ denote the NAF section and $T,L,E,A$ denote turnover, liquidity
ratio, EBE margin and financial autonomy. The selective model estimates
the probability $p$ of a recorded opening using

$$
\begin{aligned}
\operatorname{logit} p(x,c)
&= b_c + f_{T,g_T(c)}(T) + f_L(L) \\
&\quad + f_E(E) + f_{A,g_A(c)}(A) + \delta^\top m .
\end{aligned}
$$

The sector intercept $b_c$ gives the log odds at the training medians.
The maps $g_T$ and $g_A$ select a whole curve for each variable. Missing
values contribute through shared indicator coefficients $\delta$ and
flags $m$. Each observed variable contributes zero at its median.

### A construction company

For section F, the intercept is −4.14473. With all four values observed
at their medians, the fitted probability is **1.56%**. To change only
turnover to €500,000, multiply the six G1 coefficients by the centered,
scaled spline terms and add their contributions.

| Term | G1 coefficient | Spline value at €500,000 | Change in log odds |
| ---: | ---: | ---: | ---: |
| 1 | −0.075806 | 0 | 0 |
| 2 | −0.099337 | 0 | 0 |
| 3 | 0.039783 | −1.416761 | −0.056363 |
| 4 | 0.127289 | −0.016776 | −0.002135 |
| 5 | 0.157498 | 1.321803 | +0.208181 |
| 6 | −0.238509 | 0.111265 | −0.026538 |
| **Total** | | | **+0.123145** |

$$
p_F(500\,000) =
\frac{1}{1+\exp(4.14473-0.123145)} \approx 1.76\%.
$$

The fitted probability rises **from 1.56% to 1.76%**. That is a difference
of 0.20 percentage points, equivalent to a 13% increase in odds for this
profile. The comparison describes an association, without establishing
a causal effect of turnover.

## Calibration

The recorded opening rate fell from **1.079% on validation to 0.615% on
test**. All three models predicted about 0.83% on test. In the highest
risk tenth of the selective model's test predictions, the mean prediction
was 3.29% and the observed rate was 2.47%.

![Mean predicted and observed opening rates by risk decile. Points below the diagonal indicate overprediction.](sector-spline-calibration.png)

| Model | Mean test prediction | Calibration intercept | Calibration slope |
| --- | ---: | ---: | ---: |
| Shared | 0.837% | −0.314 | 1.021 |
| Selective | 0.837% | −0.314 | 1.033 |
| Fully grouped | 0.829% | −0.304 | 0.979 |

The negative intercepts show how far to shift the predicted log odds
down to match the recorded rate. We estimated each intercept with the slope fixed at one,
then estimated the slope separately with a free intercept. Adjusting the
intercept on validation increased test log loss for all three models.
The tables and plots show unadjusted predictions.

## How we compared the models

We used the first eligible filing per company in an April 2025 split of
French accounts. Each company appears in only one sample. We applied
no additional sector or turnover cutoff.

| Sample | Companies | Recorded openings | Rate |
| --- | ---: | ---: | ---: |
| Training | 281,250 | 2,970 | 1.056% |
| Validation | 70,536 | 761 | 1.079% |
| Test | 219,402 | 1,350 | 0.615% |

An opening is a judicial reorganization or liquidation recorded in
BODACC within 12 months, dated by judgment. A zero means covered
follow-up with no qualifying opening found. We excluded unresolved cases.

Training rows alone determined the spline bases and sector groups.
For each variable, the model merged sectors with similar fitted curve
contributions, weighting sectors by training size. It then estimated the
intercepts and curves jointly. Each cubic spline had six terms.

We chose `alpha` by validation log loss from 0.00001, 0.00005, 0.0002 and
0.0007. All fits converged. The test data played no part in penalty tuning.

| Model | Selected `alpha` | Validation log loss |
| --- | ---: | ---: |
| Shared | 0.00005 | 0.054201 |
| Selective | 0.0002 | 0.054181 |
| Fully grouped | 0.00005 | 0.054177 |

Earlier results on this test period informed the
choice of turnover and financial autonomy. This makes the comparison
exploratory. A prospective assessment needs a fresh period, accounting
values known to be available at prediction time and independent checks
of cases with no recorded opening.

## Fit the selective model in Python

Use a training DataFrame `X_train` with the four numeric columns below
and a sector column named `section`. Encode missing sections as `UNKNOWN`
and missing numbers as `NaN`. Set `y_train` to one for a recorded opening
and zero for covered follow-up with none found. Omit unresolved rows.
A new sector receives the common equation.

```python
import matplotlib.pyplot as plt
from structured_linear import Pliable, Spline

splines = {
    "turnover": Spline(asinh_scale=100_000),
    "liquidity": Spline(),
    "ebe": Spline(),
    "autonomy": Spline(),
}
model = Pliable(
    task="classification",
    category_feature="section",
    intercepts="category",
    intercept_penalty=1 / len(X_train),
    handle_unknown="shared",
    splines=splines,
    slope_groups={"turnover": 3, "autonomy": 3},
    alpha=0.0002,
    l1_ratio=0.5,
    tol=1e-6,
    max_iter=8000,
).fit(X_train, y_train)

print(model.formula("F"))
print(model.slope_maps_["turnover"])
model.plot_effect("turnover", group_labels={0: "G1", 1: "G2", 2: "G3"})
plt.show()
```

For shared curves, pass `slope_groups={}`. For fully grouped curves,
pass `slope_groups={name: 3 for name in splines}`. Tune each model on
your own validation data. The legend labels correspond to group IDs
within each fitted variable.

[Run the three-model workflow on simulated accounts](sector-workflow.md)
to inspect groups, validation paths, calibration and stability without
access to company records. For one curve, start with the
[short spline example](pliable.md#group-a-whole-spline).
