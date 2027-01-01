# Reuse a category map

Use `FixedGrouper` when you already know which categories should share
a group. For example, an industry classification can fix the same sector
groups for several models. The transformer accepts a single column or a
matrix, requires no target and preserves the supplied group IDs. Use
string or finite numeric labels and nonnegative integer IDs.

```python
from structured_linear import FixedGrouper

sectors = {"F": 4, "H": 4, "L": 7, "J": 9}
fixed = FixedGrouper(
    sectors, handle_unknown="use_encoded_value", unknown_value=-1
).fit([["F"], ["H"], ["L"]])

print(fixed.transform([["F"], ["J"], ["new"]]).ravel())
# [4. 9. -1.]
```

The supplied map assigns J to 9 even though J had no training rows.
The default policy raises for a label outside the map. Set
`keep_original=True` to append group IDs alongside the original labels.
`category_table()` includes the count for every supplied label, including
zero counts. A fixed partition has no merges or bootstrap stability estimate.

## Compare two models on the same groups

`Pliable` and `GroupedModel` accept a fixed grouper through `grouper=`.
In this example, the independent model fits one regression per group.
The joint model retains a separate intercept for each sector.

```python
from sklearn.linear_model import LinearRegression
from structured_linear import GroupedModel, Pliable

X = [[x, c] for c in ("F", "H", "L") for x in range(5)]
y = [2 * x + 1 if c in ("F", "H") else -x for x, c in X]

local = GroupedModel(LinearRegression(), grouper=fixed).fit(X, y)
joint = Pliable(
    grouper=fixed, task="regression", intercepts="category",
    handle_unknown="shared", alpha=0.01,
).fit(X, y)

assert local.category_map_ == joint.category_map_ == {"F": 0, "H": 0, "L": 1}
print(joint.grouper_.grouping_report_["source_group_ids"])  # [4, 7]
```

Inside either model, every training category must have an assignment.
Each model fits a clone of the grouper and uses only observed categories.
It numbers active groups consecutively from zero in ascending order of
the supplied IDs. Index `source_group_ids` by the fitted group ID to
recover the original. A sector absent from training, such as J, follows
the enclosing model's prediction policy. Here the independent model uses
the pooled fit and the joint model uses its shared equation.

**Avoid leakage.** You can reuse a partition defined independently of the
outcomes across folds. If outcomes informed the partition, fit a
[supervised grouper](groupers.md) inside each training fold. Freezing a map
learned from all rows would carry validation information into training.

## Save a different map for each predictor

With [variable-specific grouping](pliable.md#variable-specific-grouping),
`slope_maps_` contains one map per predictor. Save all maps to a single
JSON file. Pass `reports=` to retain the diagnostics for varying slopes.

```python
from structured_linear.persistence import load_maps, save_maps

model = Pliable(
    task="regression", category_feature=1, slope_groups={0: 2}, alpha=0.01
).fit(X, y)
save_maps(
    model.slope_maps_, "maps.json",
    reports=model.slope_reports_, handle_unknown=model.handle_unknown,
)

maps, reports, metadata = load_maps(
    "maps.json", return_reports=True, return_metadata=True
)
assert maps == model.slope_maps_
assert metadata["feature_order"] == [0]
assert metadata["handle_unknown"] == "error"
turnover_groups = FixedGrouper(maps[0])
```

`load_maps("maps.json")` returns just the maps. With `return_metadata=True`
alone it returns `(maps, metadata)`. Feature order covers the mapped
predictors. The recorded Pliable policy is `"error"`, `"shared"` or
`None` if omitted. It does not configure a new model automatically.

For [consensus slopes](pliable.md#consensus-grouping), the report also
preserves the category order, co-membership counts, agreement with the
bootstrap partitions and the number of pooled pilot substitutions per
category. A standalone [consensus map](groupers.md#combine-maps-into-a-consensus)
can be saved with its report even when no training counts were supplied.

The format preserves predictor names or indices and category label types. To
reuse one partition, pass its individual map to `FixedGrouper`. For
predictions with the original equations, knots and missing-value handling,
[save the fitted model](model-export.md) instead.
