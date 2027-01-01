# Category grouping before model fitting

If the partition is already known, [use FixedGrouper](reusing-groups.md)
to apply it without a target. The three supervised methods below learn
a map using outcomes.

The fitted groupers expose a dictionary from original labels to integer group
IDs in `category_map_`. Learn the map on training rows and reuse it for the
downstream model. Keep the
original labels when some coefficients will remain category-specific. The
examples below use the last column of `X_train` for the category labels.

```python
from structured_linear import GaussianCategoryGrouper, ResponseProfileGrouper

gaussian = GaussianCategoryGrouper(mode="slopes").fit(X_train, y_train)
profiles = ResponseProfileGrouper(n_groups=2).fit(X_train, y_train)
slope_groups = gaussian.category_map_
response_groups = profiles.category_map_
```

`GaussianCategoryGrouper` estimates one linear equation per category. It merges groups
by the increase in squared error from sharing the selected coefficients.
Choose `mode="full"`, `"slopes"`, or `"intercepts"`. Set `n_groups` to use a
fixed group count, or omit it to choose by Gaussian BIC along the greedy path.
For intercept sharing, `anchor` sets the common predictor reference and
defaults to zero. A category needs enough predictor variation to identify
its linear equation.

`ResponseProfileGrouper` learns common predictor cells from training features
and compares category means or event rates across those cells. The default
`mode="full"` compares response levels. Use `mode="offset"` to allow a
category-specific level shift, on the logit scale for binary targets. The
requested `n_groups` must be reachable through merges with sufficient cell
overlap.

### Choose the response-profile task

`ResponseProfileGrouper` uses the same task
names as the [model families](estimators.md#choose-a-model-and-task).

| Task | Behavior |
| --- | --- |
| `"auto"` (default) | Two class labels recognized as binary select classification. Continuous numeric targets, constant numeric targets, and numeric targets with more than two distinct values select regression. |
| `"regression"` | Compare numeric outcome means, including when a numeric response takes only two values. |
| `"classification"` | Compare event rates from exactly two labels. For labels such as `"no"` and `"yes"`, the second sorted label (`"yes"`) is the event. |

After fitting, `ResponseProfileGrouper.task_` records the selected task.
On classification fits, `classes_` holds the target labels in sorted order.
The grouper needs `y` to learn the map. Transforming new rows uses the map
and the input category. The legacy `kind="regression"` and `kind="binary"`
arguments remain available. Gaussian grouping uses least squares for
regression.

For related regression-based agglomeration, see
[clusterMLD](https://pmc.ncbi.nlm.nih.gov/articles/PMC10584088/).
The response-profile merge costs are related to
[agglomerative Bregman clustering](https://icml.cc/2012/papers/758.pdf)
and the [agglomerative information bottleneck](https://proceedings.neurips.cc/paper_files/paper/1999/file/be3e9d3f7d70537357c67bb3f4086846-Paper.pdf).


## Conditional effects

`ConditionalEffectGrouper` fits one ridge or binary logistic pilot per
category. Numeric inputs must be finite. Predictors use a single training
mean and scale across all categories. A larger positive `alpha` shrinks
the slopes more strongly in both tasks. The intercept stays unpenalized.
For logistic regression the grouper passes `alpha` directly when supported
and uses the equivalent `C=1/alpha` on older scikit-learn versions.
Binary classification accepts two labels, including strings. As in response
profiles, the second sorted label is the event. Use `task="auto"`, or
choose `"classification"` or `"regression"` explicitly.

```python
from structured_linear import ConditionalEffectGrouper

grouper = ConditionalEffectGrouper(
    n_groups=3, mode="slopes", category_feature=-1, alpha=1.0,
    on_single_class="pooled",
).fit(X_train, y_train)
print(grouper.category_table())
print(grouper.grouping_report_["pilots"])
```

| Mode | Comparison |
| --- | --- |
| `"full"` | Mean squared difference between two pilot scores over all training predictor rows |
| `"slopes"` | Same distance after subtracting each pilot's mean score |
| `"intercepts"` | Squared difference between scores at `anchor`, zero in original units by default |

For binary outcomes the score is log odds. Given two clusters with training
counts $n_A,n_B$, the merge cost is the distance between their average
profiles times $n_A n_B/(n_A+n_B)$. Cluster profiles are weighted by
category counts. The greedy path keeps the pilot equations fixed and stops
at `n_groups`. This method can extrapolate when categories occupy different
predictor ranges. It has no overlap constraint. Use response profiles if
you need an explicit shared-cell check.

Check `grouping_report_["pilots"]` for the intercept at the anchor, original-unit
slopes, event count and rank of each centered design. A rank-deficient pilot
uses the ridge penalty and receives a flag. A one-class category raises by
default. With `on_single_class="pooled"` its profile comes from a training-wide
pilot and is marked `pooled_single_class`. The final model still needs its own
support checks. The [segmentation example](segmentation.md) compares two ways
to use the same fitted grouping rule.

## Learn the map inside a pipeline

All three supervised groupers are scikit-learn transformers. They learn `category_map_` from
`X` and `y` when the pipeline is fitted, so cross-validation learns a fresh map
inside each training fold.

```python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from structured_linear import GaussianCategoryGrouper

# X contains numeric predictors followed by one nominal category column.
pipeline = make_pipeline(
    GaussianCategoryGrouper(
        category_feature=-1, mode="full", handle_unknown="use_encoded_value",
    ),
    ColumnTransformer(
        [("group", OneHotEncoder(handle_unknown="ignore"), [-1])],
        remainder="passthrough",
    ),
    Ridge(),
)
pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_valid)
```

Use `ResponseProfileGrouper(n_groups=2)` in the same position for
response-profile grouping. Use a DataFrame column name or a positional index
for `category_feature`. By default the group replaces the original category
column. With `keep_original=True`, the transformer appends the group column
so the downstream model can use original categories for unshared effects.

The default `handle_unknown="error"` raises if a category was absent from the
training fold. Set `handle_unknown="use_encoded_value"` to emit a negative
integer sentinel, `-1` by default. The downstream encoder or model determines
how to use that sentinel.

## Read the fitted report

After fitting a transformer, read `category_map_` to apply the selected groups,
or `grouping_report_` to see how they were chosen. The report uses only the
rows passed to `fit`, so reports from cross-validation describe individual
training folds. To inspect a fold after cross-validation, use
`cross_validate(..., return_estimator=True)` and retrieve the fitted grouper
from that fold's pipeline.

| Report key | What it contains |
| --- | --- |
| `category_counts` | Training row count per original category label. |
| `groups`, `selected_group_count` | The selected partition in group-ID order and its size. |
| `requested_group_count`, `selection` | The requested count, if supplied, and whether selection used that count or Gaussian BIC. |
| `merges`, `cost_metric` | The two sets of category labels in each merge, its cost, the number of groups afterward, and whether the merge contributed to the selected partition. |
| `stop_reason` | The path reached the requested count, ran to completion for BIC, or stopped at an overlap constraint. |
| `overlap` | For profile grouping, the number of fitted cells, the minimum rows per group per cell, the minimum shared cells, and the blocked pairs and their shared-cell counts if overlap stopped the path. Gaussian grouping has no cell overlap constraint. |
| `bic_by_group_count` | Gaussian BIC scores for the evaluated group counts when BIC selected the partition. |
| `task`, `classes` | For response-profile grouping, the resolved task and sorted target labels for classification. |

Costs report increases in the training merge objective. Gaussian costs are
in squared-error units. Full response profiles use cell squared error for
regression and cell log loss for binary targets. The offset mode uses
squared error after removing category-specific offsets, with weighted
logits for binary outcomes. Compare costs within a fitted path. When Gaussian
BIC selects an earlier point, the report also includes later candidate
merges and marks them outside the selected partition.

### Read the category and merge tables

`category_table()` returns one row per original category with its label,
selected group ID, and training count. `merge_table()` returns one row per
merge with the step number and the fields from the report. Both return lists
of dictionaries and can be passed directly to a DataFrame constructor.

```python
from pprint import pprint

pprint(grouper.category_table())
pprint(grouper.merge_table())
```

See the [worked grouping pipeline](grouping-pipeline-example.md) for a
complete example with cross-validation, an unseen category, and reload.

### Inspect an overlap stop

A profile merge requires at least `min_shared_cells` cells with
`min_cell_count` training rows in each of the two groups. If this condition
blocks all remaining pairs before reaching `n_groups`, the default
`on_overlap="error"` raises. With `on_overlap="keep"`, the transformer fits
with the last reachable partition and records the reason and blocked pairs.

```python
from structured_linear import ResponseProfileGrouper

X = [[0, "A"], [1, "A"], [0, "B"], [1, "B"], [9, "C"], [10, "C"]]
y = [0, 1, 0, 1, 3, 4]
grouper = ResponseProfileGrouper(
    n_groups=1,
    task="regression",
    min_leaf_rows=2,
    min_cell_count=1,
    min_shared_cells=1,
    on_overlap="keep",
).fit(X, y)

print(grouper.category_map_)
print(grouper.grouping_report_["stop_reason"])
print(grouper.grouping_report_["overlap"]["blocked_pairs"])
```

The functions also expose diagnostics through `return_report=True`,
which returns `(category_map, report)`. Use
[map persistence](getting-started.md#save-and-reload-a-category-map) when you
only need the decisions, or
[pipeline persistence](getting-started.md#save-and-reload-a-fitted-pipeline)
to retain the fitted transformer and report.


Export the report by itself if a reviewer needs counts, costs, or overlap
diagnostics without the fitted model.

```python
from structured_linear.persistence import load_grouping_report, save_grouping_report

save_grouping_report(grouper.grouping_report_, "grouping-report.json")
report = load_grouping_report("grouping-report.json")
```

The versioned JSON preserves numeric and string labels. To deploy the report
with the fitted map, pipeline, and input schema, use a
[deployment bundle](model-export.md#bundle-a-grouping-pipeline).

## Bootstrap stability

On a fitted supervised grouper, call `stability_report(X_train, y_train, n_resamples=100,
random_state=42)` with the original training data. Add `groups=company_ids`
to draw whole entities together. When passing pandas inputs, use matching,
unique, nonmissing row indexes in the same order. Entity IDs may repeat
in the values of `groups`. Arrays are paired by position. The method checks
category counts, so the caller must still supply the original training
measurements and outcomes.

Each draw fits a fresh clone. A pair's `co_membership` entry is the number
of successful draws grouping the pair together divided by `joint_counts`,
the number of successful draws containing both labels. A missing pair
receives `NaN`. Both axes use `categories` order. Inspect `n_failed` and
the individual entries in `resamples` for errors, adjusted Rand scores and
selected group counts. These describe resampling at the supplied settings.
The procedure repeats BIC selection if enabled. It does not repeat external
hyperparameter searches or estimate held-out error.

## Direct access to a category map

Call `fit` on any supervised grouper and read `category_map_` to get its training-derived
map. Existing code can also import the original functions
`group_categories`, `group_response_profiles` and `group_conditional_effects` from
`structured_linear.groupers`. Pass `return_report=True` to those functions
to receive the map and report together.
