# API reference

The estimators are available from `structured_linear.models` and `structured_linear`. See the
[estimator guide](estimators.md) for preprocessing, scoring formulas,
and tuning advice. Classifiers return probabilities in `classes_` order.
[PliableClassifier](#structured_linear.PliableClassifier) has the same constructor
parameters as [PliableRegressor](#structured_linear.PliableRegressor).

::: structured_linear.PliableRegressor
    options:
      members: [fit, predict, predict_contributions]
      inherited_members: true

::: structured_linear.PliableClassifier
    options:
      members: [fit, predict, predict_contributions, decision_function, predict_proba]
      inherited_members: true

::: structured_linear.FusedScorecardRegressor
    options:
      members: [fit, predict, score_table, predict_contributions]
      inherited_members: true

::: structured_linear.FusedScorecardClassifier
    options:
      members: [fit, predict, score_table, predict_contributions, decision_function, predict_proba]
      inherited_members: true

::: structured_linear.DataSharedLassoRegressor
    options:
      members: [fit, predict, effect_table, predict_contributions]
      inherited_members: true

::: structured_linear.DataSharedLassoClassifier
    options:
      members: [fit, predict, effect_table, predict_contributions, decision_function, predict_proba]
      inherited_members: true

::: structured_linear.CategoryFusionRegressor
    options:
      members: [fit, predict, fit_path, effect_table, predict_contributions]
      inherited_members: true

::: structured_linear.CategoryFusionClassifier
    options:
      members: [fit, predict, fit_path, effect_table, predict_contributions, decision_function, predict_proba]
      inherited_members: true

## Pipeline groupers

::: structured_linear.groupers.GaussianCategoryGrouper
    options:
      members: [fit, transform, get_feature_names_out]
      inherited_members: true

::: structured_linear.groupers.ResponseProfileGrouper
    options:
      members: [fit, transform, get_feature_names_out]
      inherited_members: true

Use the functions below when you need a map without a scikit-learn transformer.
Pass `return_report=True` to request the same diagnostics available as
`grouping_report_` after fitting a transformer.

::: structured_linear.groupers.group_categories

::: structured_linear.groupers.group_response_profiles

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
