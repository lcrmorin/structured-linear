# Structured Linear

[![PyPI version](https://img.shields.io/pypi/v/structured-linear)](https://pypi.org/project/structured-linear/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](getting-started.md)
[![scikit-learn 1.6+](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikitlearn&logoColor=white)](getting-started.md)
[![Tests on main](https://github.com/lcrmorin/structured-linear/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/lcrmorin/structured-linear/actions/workflows/tests.yml?query=branch%3Amain)

Structured Linear fits interpretable regression and binary classification
models with the scikit-learn interface. Use a grouper to learn a reusable
category map, or let a model learn different groups for each predictor.

[Install 0.5.1 and fit your first model](getting-started.md)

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
| [Gaussian category grouping](groupers.md#gaussian-regression) | You need a map based on shared linear effects before fitting a predictor | `GaussianCategoryGrouper` |
| [Response-profile grouping](groupers.md#response-profiles) | You need a map based on outcome profiles in common predictor cells | `ResponseProfileGrouper` |

[Group several sector effects together or learn joint numeric bins](multivariate.md)
with `JointGroups` and `MultivariateBinner`. With `JointGroups`, you can require [minimum rows and events](multivariate.md#minimum-rows-and-events)
in each group.

## Models

| Method | Use it when | Entry point |
| --- | --- | --- |
| [Independent models by group](segmentation.md) | Fit an estimator for each group and a fallback for sparse or unseen labels | `GroupedModel()` |
| [Pliable lasso](pliable.md) | Share slopes or entire curves by category, or vary slopes with numeric modifiers | `Pliable()` |
| [Fused scorecard](fused.md) | Neighboring bands can share a score | `FusedScorecard()` |
| [Data-shared lasso](data-shared.md) | Segments mostly behave alike but may need different slopes | `DataSharedLasso()` |
| [Category fusion](category-fusion.md) | Unordered categories can share full equations or selected effects | `CategoryFusion()` |

The [estimator guide](estimators.md) compares input formats and preprocessing.
The [API reference](api.md) lists parameters and fitted attributes.

<a id="inspect-and-compare-fits"></a>
<a id="explain-or-deploy-a-fit"></a>

## Tools

- [Inspect model summaries and penalty paths](model-tools.md) or [explain a prediction](estimators.md#explain-individual-predictions).
- [Select a model](model-selection.md) with cross-validation, stability and effective degrees of freedom.
- [Learn consensus groups](pliable.md#consensus-grouping) and [diagnose logistic separation](model-selection.md#diagnose-separation).
- [Check group support and stability](group-diagnostics.md) across categories and predictors.
- [Compare predictions](evaluation.md) on the same rows and check calibration.
- [Reuse category maps](reusing-groups.md) for one or more predictors.
- [Save and export](model-export.md) fitted pipelines, category maps and SQL scoring equations.

## Examples and benchmarks

| Task | Worked examples and results |
| --- | --- |
| Check sector grouping over time | [Six expanding folds on BODACC first filings](model-selection.md#expanding-time-folds) |
| Learn groups inside each training fold | [Train and deploy a grouping pipeline](grouping-pipeline-example.md) |
| Explore how penalties change a fit | [Merge scorecard bins](fused-example.md) or [trace conditional slopes](real-data-example.md) |
| Compare classifiers with ridge logistic regression | [German Credit and simulated data](benchmark.md#ridge-versus-three-structured-classifiers) |
| Decide whether loan purposes need separate equations | [Shared and separate slopes](data-shared-example.md) and [category fusion](benchmark.md#category-fusion-on-german-credit) |
| Decide which sector curves to share | [Run the simulation](sector-workflow.md), [inspect French sector curves](sector-splines.md) or [compare the BODACC results](benchmark.md#french-corporate-insolvency-bodacc) |

## When not to use it

Use ordinary linear or logistic regression when one equation is enough.
On German Credit, the structured classifiers showed no clear predictive
advantage over ridge logistic regression.

## Hardware compatibility

Groupers, `GroupedModel` and categorical `Pliable` use CPU inputs.
See [array and device support](estimators.md#array-api-and-grid-search)
for numeric estimators.

Structured Linear is distributed under the [BSD 3-Clause license](https://github.com/lcrmorin/structured-linear/blob/main/LICENSE).
