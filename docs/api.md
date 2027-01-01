# API reference

## Pipeline groupers

::: structured_linear.ConditionalEffectGrouper
    options:
      members: [fit, transform, get_feature_names_out, category_table, merge_table, stability_report]
      inherited_members: true

::: structured_linear.FixedGrouper
    options:
      members: [fit, transform, get_feature_names_out, category_table]
      inherited_members: true

::: structured_linear.GaussianCategoryGrouper
    options:
      members: [fit, transform, get_feature_names_out, category_table, merge_table, stability_report]
      inherited_members: true

::: structured_linear.ResponseProfileGrouper
    options:
      members: [fit, transform, get_feature_names_out, category_table, merge_table, stability_report]
      inherited_members: true

Read `category_map_` after fitting to use the map on its own. The original
[map functions](groupers.md#direct-access-to-a-category-map) remain available
for callers that already use them.

### Multivariate grouping and binning

[Compare weighted category groups and joint numeric bins](multivariate.md).

::: structured_linear.JointGroups

::: structured_linear.MultivariateBinner
    options:
      members: [fit, transform, get_feature_names_out, bin_table]

### Consensus grouping

::: structured_linear.ConsensusGroups

::: structured_linear.consensus_map

## Independent models

::: structured_linear.GroupedModel
    options:
      members: [fit, predict, predict_proba, predict_groups, group_table, effect_table, performance_table]

## Model families

Each family has one entry point. By default it infers the task from the
training target at fit time. Pass `task="classification"` or
`task="regression"` to select explicitly. The options after `task` are the
constructor parameters of the corresponding
[concrete estimator](estimator-classes.md).

::: structured_linear.Pliable

With `category_feature`, use `formula(category)` to inspect an equation
and `effect_curve(feature)` to extract its curves. To label the lines,
pass a map of group IDs to legend text, for example
`plot_effect("turnover", group_labels={0: "G1", 1: "G2"})`.
[Read the equations and effect plots](pliable.md#inspect-a-fitted-equation).

Inspect a predictor or a combination of maps with `group_table(by=...)`,
`performance_table(X, y, by=...)` and `stability_report(X, y, by=...)`.
See [training support, evaluation and stability](group-diagnostics.md)
for arguments and returned fields.

### Spline basis

::: structured_linear.Spline
    options:
      members: [fit, transform, get_feature_names_out]

### Other model families

::: structured_linear.FusedScorecard

::: structured_linear.DataSharedLasso

::: structured_linear.CategoryFusion

## Inspect fitted models

[Choose a tool by model family](model-tools.md).

::: structured_linear.summary

::: structured_linear.fit_path

::: structured_linear.path_table

::: structured_linear.plot_coefficients

::: structured_linear.plot_groups

## Model selection

[Compare fixed structures and quantify shrinkage](model-selection.md).
Use the same unweighted training rows throughout.

::: structured_linear.cross_validate_models

::: structured_linear.select_by_cv

::: structured_linear.separation_diagnostics

::: structured_linear.information_criteria

::: structured_linear.compare_information_criteria

::: structured_linear.effective_degrees_of_freedom

## Evaluate fixed predictions

[Compare the same rows and interpret calibration](evaluation.md).

::: structured_linear.compare_models

::: structured_linear.calibration_table

::: structured_linear.plot_calibration

::: structured_linear.monitor

## Persistence

::: structured_linear.save_maps

::: structured_linear.load_maps

::: structured_linear.persistence.save_mapping

::: structured_linear.persistence.load_mapping

::: structured_linear.persistence.save_model

::: structured_linear.persistence.load_model

::: structured_linear.persistence.save_grouping_report

::: structured_linear.persistence.load_grouping_report

## Deployment bundles

::: structured_linear.deployment.save_bundle

::: structured_linear.deployment.load_bundle

::: structured_linear.deployment.DeploymentBundle
    options:
      members: [validate_inputs, predict, predict_proba]
