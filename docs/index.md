# Structured Linear

[![PyPI version](https://img.shields.io/pypi/v/structured-linear)](https://pypi.org/project/structured-linear/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](getting-started.md)
[![scikit-learn 1.6+](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikitlearn&logoColor=white)](getting-started.md)
[![Tests on main](https://github.com/lcrmorin/structured-linear/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/lcrmorin/structured-linear/actions/workflows/tests.yml?query=branch%3Amain)

Structured Linear fits interpretable regression and binary classification
models with the scikit-learn interface. Use a grouper to learn a reusable
category map, or let a model learn different groups for each predictor.

[Install 0.4.1 and fit your first model](getting-started.md)

## AI assistance and review status

AI tools generated much of the code, documentation and test suite.
Human review has been limited. The implementation and statistical methods
have not undergone an independent, in-depth review. Validate the package
on your own data before relying on it for consequential decisions.

## Groupers

| Method | Use it when | Entry point |
| --- | --- | --- |
| [Conditional effect grouping](groupers.md#conditional-effects) | Compare regularized regression or logit predictions on common predictor values | `ConditionalEffectGrouper` |
| [Fixed grouping](reusing-groups.md) | Reuse a known partition without a target | `FixedGrouper` |
| [Gaussian category grouping](groupers.md) | You need a map based on shared linear effects before fitting a predictor | `GaussianCategoryGrouper` |
| [Response-profile grouping](groupers.md) | You need a map based on outcome profiles in common predictor cells | `ResponseProfileGrouper` |

[Worked grouping pipeline](grouping-pipeline-example.md)

## Models

| Method | Use it when | Entry point |
| --- | --- | --- |
| [Independent models by group](segmentation.md) | Fit an estimator for each group and a fallback for sparse or unseen labels | `GroupedModel()` |
| [Pliable lasso](pliable.md) | Share slopes or entire curves by category, or vary slopes with numeric modifiers | `Pliable()` |
| [Fused scorecard](fused.md) | Neighboring bands can share a score | `FusedScorecard()` |
| [Data-shared lasso](data-shared.md) | Segments mostly behave alike but may need different slopes | `DataSharedLasso()` |
| [Category fusion](category-fusion.md) | Unordered categories can share full equations or selected effects | `CategoryFusion()` |

[Which accounting curves vary by sector?](sector-splines.md)
See how construction shares its turnover curve with real estate and its
financial autonomy curve with transport. The example compares three
models on French company accounts, including AUC and calibration.

The [API reference](api.md) lists parameters and fitted attributes.
The [estimator guide](estimators.md) compares input formats and preprocessing.
The [benchmarks](benchmark.md) compare classifiers on German Credit and
simulated data. The [BODACC case study](benchmark.md#french-corporate-insolvency-bodacc)
compares shared and grouped curves on French company accounts.

## Inspect and compare fits

[Compare three sector models on simulated accounts](sector-workflow.md).
Choose penalties on validation rows, then inspect group membership,
curve support and calibration on the same test sample.

- [Model summaries and penalty paths](model-tools.md)
- [Group support and stability](group-diagnostics.md)
- [Paired comparisons, calibration and monitoring](evaluation.md)
- [Fixed groups and saving multiple maps](reusing-groups.md)

## Explain or deploy a fit

- Use the [estimator guide](estimators.md#explain-individual-predictions) to inspect fitted effects and explain a prediction.
- Use the [save and export guide](model-export.md) to choose between a fitted Python pipeline, a standalone category map, or scoring equations for SQL.

## When not to use it

Use ordinary linear or logistic regression when one equation is enough.
The [German Credit comparison](benchmark.md) found no clear predictive
advantage over simpler models.

## Hardware compatibility

Groupers, `GroupedModel` and categorical `Pliable` use CPU inputs.
See [array and device support](estimators.md#array-api-and-grid-search)
for numeric estimators.

Structured Linear is distributed under the [BSD 3-Clause license](https://github.com/lcrmorin/structured-linear/blob/main/LICENSE).
