# How much evidence supports a group?

In the [French accounts example](sector-splines.md), two sectors can
share their turnover curve and use different financial autonomy curves.
Use `by` to choose which of those groupings to inspect. The grouping
you inspect has no effect on the predictions.

## Training support

The examples use a [categorical Pliable fit](sector-splines.md#fit-the-selective-model-in-python)
with a sector column named `section`. Names and indices refer to the
original input columns, including the category column when counting
positions. The same calls work for linear terms and splines.

```python
for row in model.group_table(by="turnover"):
    print(row["categories"], row["count"], row["events"])
    print(row["features"]["turnover"])

crossed = model.group_table(by=["turnover", "autonomy"])
original = model.group_table(by="section")
```

| Selection | What one row represents |
| --- | --- |
| `by="section"` | One original sector, identified by its label |
| `by="turnover"` | Sectors using the same fitted turnover map ID |
| `by=["turnover", "autonomy"]` | One observed pair of map IDs, in that order |
| Omit `by` | The fitted `category_map_`, which holds original category codes when using `slope_groups` |

Group IDs apply within a fit and a predictor. Compare member labels
across fits. A predictor with one shared curve has only one slope group.
You can also use `by="category"` for original labels unless a predictor
is already named `category`.

### Crossed groups

The [French accounts comparison](sector-splines.md#which-sectors-share-a-curve)
has three turnover curves and three financial autonomy curves. Each cell
below lists the sector labels with that pair of curves. A darker cell
contains more labels. `UNKNOWN` is a training label for missing sector
information.

![Three turnover rows crossed with three autonomy columns. Eight cells contain sectors. Turnover G3 and autonomy G1 have no joint observations.](crossed-sector-maps.png)

Construction (F) and real estate (L) share turnover group G1, but only
construction shares both curves with transport (H). The empty cell gives
no row in `crossed`. For the eight observed combinations, use the company
and event counts to check how much support each has.

### Count observations and companies

Each positive-weight row counts once. `observed` is the mean target for
regression and the fraction of `classes_[1]` for classification.
Classification rows also include `events`, `non_events` and
`single_class`. Check both class counts before comparing rare outcomes.
A group can contain many rows but too few events for a precise estimate.
For a joint slope map, use [minimum rows and events](multivariate.md#minimum-rows-and-events)
to constrain training support. Check the observed counts again on later
rows and on intersections of different maps.

To count distinct companies without keeping their IDs in the fitted model,
supply both training labels and IDs for the positive-weight rows, in the
same order. A company present in several sectors counts once within each
reported group. Group totals therefore need not add to a portfolio total.

```python
training = model.group_table(
    by="turnover", categories=X_train["section"], entity_ids=train_company_ids
)
evaluation = model.performance_table(
    X_valid, y_valid, by="turnover", entity_ids=valid_company_ids
)
print(training[0]["n_entities"], evaluation[0]["n_entities"])
```

`GroupedModel` accepts the same entity arguments with its single grouping.
Training counts are checked against the fitted groups. The caller must
still pair each company with the correct sector.

For every predictor, `features` records the number of missing values and
the observed minimum and maximum in original units. Both bounds are
`None` if every value is missing. These statistics use training rows
before clipping. To see the part of the plotted range with observations,
use the optional plotting dependency.

```python
model.plot_effect("turnover", show_support=True)
```

Each colored bar spans the group's observed range within the displayed
grid. The legend counts nonmissing training measurements. A wide bar
alone says little about how densely the observations cover that range.

## Evaluation

Apply the same map to a separate evaluation sample.

```python
rows = model.performance_table(X_valid, y_valid, by=["turnover", "autonomy"])
for row in rows:
    print(row["group"], row["count"], row["auc"], row["calibration_slope"])
```

Only groups present in the evaluation sample appear. `categories`
lists the labels observed in that sample. Under `handle_unknown="shared"`
unseen sectors share a separate `group=None` row with `fallback=True`.
The default policy raises for unseen sectors.

Regression reports RMSE and MAE. For binary outcomes, check event counts,
mean predictions, observed rates, AUC, accuracy, log loss and Brier
score. The calibration intercept fixes the log-odds slope to one. The
calibration slope uses a separate fit with a free intercept. A group
with one class has `None` for AUC and both calibration diagnostics.
A constant score or separation also makes the slope unavailable.

## Stability

Choose the comparison that answers your question.

| Question | Measure | What changes? |
| --- | --- | --- |
| Which labels usually belong together when learning a map? | [`ConsensusGroups`](pliable.md#consensus-grouping) and `slope_reports_[key]["mean_ari"]` | Resample within category, holding the training basis fixed. Compare each input partition with the resulting consensus. |
| Would the whole procedure learn the same map on another sample? | `stability_report` | Bootstrap the raw rows or entities and fit the entire estimator again, including knots. |
| Does the map persist as the available history grows? | [`select_by_cv`](model-selection.md#choose-by-loss-stability-and-complexity) and `by_feature` | Compare independently learned maps across training windows on their common categories. Score later outcomes separately. |

The first measure uses the draws that constructed the consensus. A high
value can coexist with poor agreement across months. A full bootstrap
of a consensus estimator nests the inner draws within each outer refit.

### Bootstrap the whole fit

Use the original training inputs, including the same sample weights if
applicable. For repeated companies, pass a vector of company IDs as
`groups` to draw entire companies together. The default resamples rows.

For pandas inputs, use unique, nonmissing row indexes in the same order
for `X`, `y`, `groups` and `sample_weight`. Include zero-weight rows in
each input. Pliable checks alignment before dropping those rows. Company
IDs may repeat in the values of `groups`. With arrays, row order is the
caller’s responsibility.

```python
report = model.stability_report(
    X_train, y_train, by="turnover", n_resamples=20, random_state=42
)
print(report["categories"])
print(report["co_membership"], report["joint_counts"])
print(report["n_failed"])
```

Omit `by` to get a dictionary of reports keyed by predictor, or pass
a list to assess a combination. Each draw refits the estimator once,
including spline knots, sector maps and coefficients. Keep external
hyperparameters fixed. A draw with an infeasible group count or a
convergence warning counts as a failure. Inspect `resamples` for errors,
group sizes and adjusted Rand scores.

For each pair of labels, `joint_counts` counts successful draws containing
both labels. `co_membership` is the fraction of those draws that put the
labels together. Let $\mathcal B_{cd}$ contain the successful draws with both labels
$c$ and $d$. For the map $g_b$ learned in draw $b$, the estimate is

$$
\widehat P_{cd}=\frac{1}{|\mathcal B_{cd}|}
\sum_{b\in\mathcal B_{cd}}\mathbf{1}\{g_b(c)=g_b(d)\}.
$$

If 12 of 20 draws contain both labels and succeed, and nine of those
12 put them together, the reported fraction is $9/12=0.75$.
A pair with no joint draws gets `NaN`. Group numbering
can change across draws without changing this fraction. A common curve
or a fixed partition has deterministic membership where both labels are
present. With many categories, request one variable at a time to limit
the number of square matrices in memory.

## Spline groupers

A separate `grouper` receives expanded predictors. Use the model's
`stability_report` with raw rows so the basis is relearned on each
draw. To inspect a standalone grouper, use its own
[stability report](groupers.md#bootstrap-stability).

For a Gaussian regression grouper, an unused missingness flag would
make every category's design rank deficient. Pliable omits all-zero
spline flags from the Gaussian grouping fit and keeps them in the scoring
equation. With an explicit anchor on the full expanded design, use zero
for omitted flags. The remaining columns must still have full rank
within each category. Check tied values, sparse categories and predictors
that are constant within a category if this requirement fails.
