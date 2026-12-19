# API reference

## Model families

Each family has one entry point. By default it infers the task from the
training target at fit time. Pass `task="classification"` or
`task="regression"` to select explicitly. The options after `task` are the
constructor parameters of the corresponding
[concrete estimator](estimator-classes.md).

::: structured_linear.Pliable

::: structured_linear.FusedScorecard

::: structured_linear.DataSharedLasso

::: structured_linear.CategoryFusion

## Pipeline groupers

::: structured_linear.GaussianCategoryGrouper
    options:
      members: [fit, transform, get_feature_names_out, category_table, merge_table]
      inherited_members: true

::: structured_linear.ResponseProfileGrouper
    options:
      members: [fit, transform, get_feature_names_out, category_table, merge_table]
      inherited_members: true

Read `category_map_` after fitting to use the map on its own. The original
[map functions](groupers.md#direct-access-to-a-category-map) remain available
for callers that already use them.

## Persistence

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
