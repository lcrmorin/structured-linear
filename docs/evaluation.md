# Compare predictions and check calibration

Use these helpers on scores from an already fitted model. Choose preprocessing,
groups, penalties and any recalibration on training and validation data.
Reserve test outcomes for the final comparison. None of the helpers changes
a model or adjusts its predictions.

## Compare the same rows

Pass one score vector per model. For binary classification, use each
model's probability of the same event. For example, with labels
`"no"` and `"yes"`, locate `"yes"` in each fitted `classes_` and set
`positive_label="yes"`. For regression, use `task="regression"` and
pass predictions in the original outcome units.

```python
from structured_linear import compare_models

y = [0, 0, 1, 0, 1, 0, 1, 1]
scores = {
    "shared": [0.1, 0.3, 0.3, 0.4, 0.6, 0.6, 0.7, 0.8],
    "grouped": [0.2, 0.2, 0.4, 0.3, 0.4, 0.6, 0.9, 0.8],
}
results = compare_models(
    y, scores, reference="shared", n_resamples=200, random_state=5
)
for row in results:
    print(row["model"], row["auc"], row["log_loss"])
    print(row["differences"], row["intervals"], row["valid_resamples"])
```

Plain arrays use row order. For independently prepared score files, supply
`row_ids` alongside the outcomes and `prediction_ids` as a dictionary with
one ID vector per model. The helpers reject duplicate IDs and order
mismatches. Indexed pandas Series must also agree on row order. The
comparison never joins or drops rows.

- AUC measures the probability that a randomly selected event scores above
  a non-event, counting ties as half. Higher is better.
- Log loss averages $-y\log(p)-(1-y)\log(1-p)$ with numerical clipping.
  The Brier score averages $(y-p)^2$. Lower is better for both.
- Regression reports mean absolute error and the square root of the mean
  squared error. Both are in outcome units.

Each difference is the candidate's score minus the reference score.
For log loss, let $\ell_i(p)$ denote the loss on row $i$. On matched
predictions $p_i$ and reference predictions $r_i$, the comparison is

$$
\Delta L=\frac{1}{n}\sum_{i=1}^{n}
\left[\ell_i(p_i)-\ell_i(r_i)\right].
$$

A negative log loss difference favors the candidate. With `n_resamples`
above zero, all models use the same bootstrap draws. Set `groups=entity_ids`
to draw whole entities and keep all their observations together. Each
`intervals` entry gives the central percentile interval for that difference
at the requested `confidence` (default 95%). Check `valid_resamples`.
AUC is undefined for a draw containing one class, and intervals with fewer
than two usable draws return `None`. These intervals condition on the
fitted scores and exclude training and selection variability.

### Compare within sectors

Use `by` for the reporting strata and `groups` for the units to resample.
For example, compare the same models within each sector and draw whole
companies for the paired intervals.

```python
sector = ["L", "F", "F", "L", "L", "F", "L", "F"]
company = [11, 12, 12, 13, 14, 15, 16, 17]
for row in compare_models(
    y, scores, by=sector, groups=company, n_resamples=20, random_state=5
):
    print(row["group"], row["model"], row["count"], row["auc"])
```

The output follows first appearance of each stratum, then model order.
Pass one string or finite number per row. An explicit `None` label keeps
pooled rows from `GroupedModel.predict_groups` together. Invalid labels
such as `NaN` raise an error. A stratum with a single outcome class stays
in the report with `auc=None`. Each stratum has its own bootstrap draws,
using only the rows of each entity within that stratum. Omit `by` to
obtain the overall comparison.

## Inspect predicted probabilities

```python
import matplotlib.pyplot as plt
from structured_linear import calibration_table, plot_calibration

report = calibration_table(y, scores["shared"], n_bins=4)
print(report["calibration_intercept"], report["calibration_slope"])
print(report["bins"])

fig, ax = plt.subplots()
for name, p in scores.items():
    plot_calibration(y, p, n_bins=4, ax=ax, label=name)
plt.show()
```

Each point compares the mean prediction with the observed rate, with its
sample size alongside. Set `show_counts=False` to hide annotations.
The bins approximate equal counts. Tied scores stay together, so there
may be fewer bins than requested. Points below the diagonal indicate
overprediction. See the [sector example](sector-splines.md#calibration)
for an application to rare events.

Two separate logistic fits summarize calibration. Let $s=\log(p/(1-p))$.
The calculations clip probabilities away from zero and one at machine
precision for computing $s$.

| Field | Equation for the observed event rate $q$ | Ideal value |
| --- | --- | ---: |
| `calibration_intercept` | $\operatorname{logit}(q)=a+s$, estimate $a$ | 0 |
| `calibration_slope` | $\operatorname{logit}(q)=b+c\,s$, estimate $b$ and report $c$ | 1 |

A negative offset indicates overprediction on average. A slope below one
suggests predictions are too spread out on the log-odds scale. Both
estimates return `None` with one observed class. A constant score, separation
or a failed slope fit leaves the slope undefined. Inspect the event counts
before interpreting small groups. The eight rows above illustrate the API
and are too few for reliable inference.

### Two ways calibration can fail

![A negative intercept puts the curve below the diagonal. A slope of 0.55 puts low predictions above the diagonal and high predictions below it.](calibration-shapes.png)

These are illustrative curves from the two equations above. On the left,
a predicted 50% corresponds to an event probability of about 33%.
On the right, a prediction of 50% is correct, but 90% corresponds to
about 77%. Both curves preserve the ordering of predictions. AUC alone
cannot detect either problem.

## Monitor a new sample

```python
from structured_linear import monitor

report = monitor(["F", "F", "L", "L"], ["F", "F", "F", "H"])
print(report["unseen_rate"])       # 0.25
print(report["total_variation"])   # 0.5
print(report["categories"])
```

Use one original category label per observation. The unseen rate is the
share of current observations whose label was absent from the reference.
Total variation is half the sum of absolute changes in category shares,
ranging from zero for equal distributions to one for disjoint samples.

Add `reference_scores` and `current_scores` for the change in mean
predicted probability. Once outcomes are available, add `reference_y`
and `current_y` to compare event rates and calibration. The `changes`
dictionary subtracts reference values from current values for fields
available in both periods. Each period may have its own number of rows.
