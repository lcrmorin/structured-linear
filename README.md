# Structured Linear

[![PyPI version](https://img.shields.io/pypi/v/structured-linear)](https://pypi.org/project/structured-linear/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://lcrmorin.github.io/structured-linear/getting-started/)
[![scikit-learn 1.6+](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikitlearn&logoColor=white)](https://lcrmorin.github.io/structured-linear/getting-started/)
[![Tests on main](https://github.com/lcrmorin/structured-linear/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/lcrmorin/structured-linear/actions/workflows/tests.yml?query=branch%3Amain)

Structured Linear fits interpretable regression and binary classification
models with the scikit-learn interface. Use a grouper to learn a reusable
category map, or let a model learn different groups for each predictor.

## AI assistance and review status

AI tools generated much of the code, documentation and test suite.
Human review has been limited. The implementation and statistical methods
have not undergone an independent, in-depth review. Validate the package
on your own data before relying on it for consequential decisions.

## Groupers

| Grouper | Use it to |
| --- | --- |
| `ConditionalEffectGrouper` | Group categories by full, centered or reference predictions from ridge or logistic pilot models. |
| `FixedGrouper` | Reuse a known map without a target, preserving the original group IDs. |
| `GaussianCategoryGrouper` | Share full linear equations, slopes only, or intercepts only across categories. |
| `ResponseProfileGrouper` | Group categories with similar continuous or binary response profiles in common predictor cells. |

Fit a grouper on training data or inside a scikit-learn pipeline, then read
`category_map_` for the mapping and `grouping_report_` for the diagnostics.
[Grouping guide](https://lcrmorin.github.io/structured-linear/groupers/) · [References](#references)

[Group multiple effects or learn joint numeric bins](https://lcrmorin.github.io/structured-linear/multivariate/)
with `JointGroups` and `MultivariateBinner`. With `JointGroups`, you can require [minimum rows and events](https://lcrmorin.github.io/structured-linear/multivariate/#minimum-rows-and-events)
in each group.

## Models

| What you want to do | Entry point |
| --- | --- |
| Fit independent models per category or learned group, with a pooled fallback | `GroupedModel()` |
| Vary slopes with numeric modifiers or share linear and spline effects by category | `Pliable()` |
| Build a scorecard that can merge adjacent bins | `FusedScorecard()` |
| Fit shared slopes with sparse segment-specific adjustments | `DataSharedLasso()` |
| Fuse equations or selected effects across unordered categories | `CategoryFusion()` |

[Compare independent group models with Pliable](https://lcrmorin.github.io/structured-linear/segmentation/)
or [share slopes by predictor](https://lcrmorin.github.io/structured-linear/segmentation/#different-groups-for-different-slopes).

<a id="inspect-and-compare-models"></a>

## Tools

- [Inspect a penalty path](https://lcrmorin.github.io/structured-linear/model-tools/) with `fit_path` and `path_table`.
- [Select a model](https://lcrmorin.github.io/structured-linear/model-selection/) with cross-validation, AIC, AICc, BIC and effective degrees of freedom.
- [Learn consensus groups](https://lcrmorin.github.io/structured-linear/pliable/#consensus-grouping) for slopes and splines, then [diagnose separation](https://lcrmorin.github.io/structured-linear/model-selection/#diagnose-separation) when logistic criteria are unavailable.
- [Check group support and stability](https://lcrmorin.github.io/structured-linear/group-diagnostics/) for a single predictor or a combination of maps.
- [Compare predictions](https://lcrmorin.github.io/structured-linear/evaluation/) with paired intervals, calibration plots and sector breakdowns.
- [Reuse a partition](https://lcrmorin.github.io/structured-linear/reusing-groups/) or save several predictor maps together.
- [Save and export](https://lcrmorin.github.io/structured-linear/model-export/) fitted models, category maps and SQL scoring equations.

## Examples and benchmarks

- [Train and deploy a grouping pipeline](https://lcrmorin.github.io/structured-linear/grouping-pipeline-example/) that learns a map in each training fold and handles unseen categories.
- [Build a fused scorecard](https://lcrmorin.github.io/structured-linear/fused-example/) or [trace conditional slopes](https://lcrmorin.github.io/structured-linear/real-data-example/).
- [Compare classifiers on German Credit and simulated data](https://lcrmorin.github.io/structured-linear/benchmark/#ridge-versus-three-structured-classifiers).
- Explore loan purposes with [shared and separate slopes](https://lcrmorin.github.io/structured-linear/data-shared-example/) or [category fusion](https://lcrmorin.github.io/structured-linear/benchmark/#category-fusion-on-german-credit).
- [Run the sector simulation](https://lcrmorin.github.io/structured-linear/sector-workflow/), [inspect fitted sector curves](https://lcrmorin.github.io/structured-linear/sector-splines/) and [compare the retrospective BODACC results](https://lcrmorin.github.io/structured-linear/benchmark/#french-corporate-insolvency-bodacc).

## Install

Use Python 3.11+ and scikit-learn 1.6+. To install version 0.5.1, run

```bash
python -m pip install "structured-linear==0.5.1"
```

For charts and the DataFrame examples, run
`python -m pip install "structured-linear[plot]==0.5.1" pandas`.

## Fit a model

```python
from structured_linear import Pliable

model = Pliable(modifier_features=[1], alpha=0.05)
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

By default, the model infers binary classification for two class labels
and regression for other numeric targets. Set `task="regression"` or
`task="classification"` to override inference or when a cross-validation
tool needs the task before fitting. [Model interface and task detection](https://lcrmorin.github.io/structured-linear/estimators/#choose-a-model-and-task)

## Plot a fitted sector effect

For a training DataFrame with `turnover`, `liquidity` and `section`, fit
three turnover curves, one common liquidity curve and a separate intercept
per sector. Here `"F"` is an observed sector.

```python
from structured_linear import Pliable, Spline

model = Pliable(
    category_feature="section",
    splines={"turnover": Spline(asinh_scale=100_000), "liquidity": Spline()},
    slope_groups={"turnover": 3},
    intercepts="category",
    intercept_penalty=1 / len(X_train),
    alpha=0.0002,
).fit(X_train, y_train)

print(model.formula("F"))
print(model.group_table(by="turnover"))
ax = model.plot_effect("turnover", show_support=True)
```

[Try the self-contained example](https://lcrmorin.github.io/structured-linear/pliable/#group-a-whole-spline)
to inspect groups and equations. Choose `alpha` on validation data.

## Fit a lending-style classifier

This toy example uses scaled duration as a predictor and loan purpose as the segment label. The final column selects the segment and is excluded from the numeric predictor matrix.

```python
from structured_linear import DataSharedLasso

applications = [
    [-1.5, "car"], [-0.5, "car"], [0.5, "car"], [1.5, "car"],
    [-1.5, "household"], [-0.5, "household"],
    [0.5, "household"], [1.5, "household"],
]
bad_credit = [0, 0, 1, 1, 1, 1, 0, 0]

model = DataSharedLasso(task="classification", segment_feature=1, alpha=0.02).fit(applications, bad_credit)
new_applications = [[0.5, "car"], [0.5, "household"]]
print(model.predict_proba(new_applications)[:, 1])  # Probability of label 1.
```

For cross-validation, fit scaling or binning inside each training fold. Pliable accepts numeric modifier columns or one nominal `category_feature`. Fused scorecards take ordered bin codes. Data-shared estimators take a designated segment column and use the shared fit for an unseen segment.

- [API reference](https://lcrmorin.github.io/structured-linear/api/)
- [Estimator guide and preprocessing](https://lcrmorin.github.io/structured-linear/estimators/)
- [Category fusion guide](https://lcrmorin.github.io/structured-linear/category-fusion/)
- [Version history](https://lcrmorin.github.io/structured-linear/versions/)

## When not to use it

Start with ordinary linear or logistic regression when a single equation
is sufficient. On German Credit, the structured classifiers showed no
clear predictive advantage over ridge logistic regression.

Groupers, `GroupedModel` and categorical `Pliable` use CPU inputs.
See [array and device support](https://lcrmorin.github.io/structured-linear/estimators/#array-api-and-grid-search)
for numeric estimators.

## References

### Conditional effect grouping

`ConditionalEffectGrouper` applies count-weighted Ward merging to pilot
predictions on a shared predictor distribution. The full and centered
distances are computed on the logit scale for classification.
[The grouping guide](https://lcrmorin.github.io/structured-linear/groupers/#conditional-effects) defines the
metric and explains the extrapolation risk when predictor ranges differ.

### Gaussian category grouping

- Gregory C. Chow (1960) derives the increase in residual sum of squares under equality restrictions on regression coefficients. The Gaussian grouper uses this loss comparison as a merge cost. [*Tests of Equality Between Sets of Coefficients in Two Linear Regressions*](https://doi.org/10.2307/1910133)
- Junyi Zhou, Ying Zhang, and Wanzhu Tu (2023) use the cost of pooling separate fitted curves for hierarchical agglomeration. Their method is a close precedent for regression-based merging. [*clusterMLD: An Efficient Hierarchical Clustering Method for Multivariate Longitudinal Data*](https://doi.org/10.1080/10618600.2022.2149540)

### Response-profile grouping

- Joe H. Ward Jr. (1963) develops hierarchical merging by minimizing the increase in a chosen objective. The continuous full-profile cost uses this squared-error principle within predictor cells. [*Hierarchical Grouping to Optimize an Objective Function*](https://doi.org/10.1080/01621459.1963.10500845)
- Noam Slonim and Naftali Tishby (1999) develop bottom-up merging based on information loss. Their criterion is related to the loss from pooling binary event rates. [*Agglomerative Information Bottleneck*](https://proceedings.neurips.cc/paper_files/paper/1999/file/be3e9d3f7d70537357c67bb3f4086846-Paper.pdf)
- Scott Gaffney and Padhraic Smyth (2003) use random effects to account for individual differences when clustering curves. This is related work for the offset-adjusted profile mode. [*Curve Clustering with Random Effects Regression Mixtures*](https://proceedings.mlr.press/r4/gaffney03a.html)
- Matus Telgarsky and Sanjoy Dasgupta (2012) give an agglomerative framework for merge costs based on Bregman divergences, including squared-error and information-loss criteria. [*Agglomerative Bregman Clustering*](https://icml.cc/2012/papers/758.pdf)

### Structured estimators

- Robert Tibshirani, Michael Saunders, Saharon Rosset, Ji Zhu, and Keith Knight (2005). Structured Linear uses the successive-difference penalty on ordered bin effects. [*Sparsity and Smoothness Via the Fused Lasso*](https://doi.org/10.1111/j.1467-9868.2005.00490.x)
- Samuel M. Gross and Robert Tibshirani (2016). [*Data Shared Lasso: A Novel Tool to Discover Uplift*](https://doi.org/10.1016/j.csda.2016.02.015)
- Robert Tibshirani and Jerome Friedman (2020). [*A Pliable Lasso*](https://doi.org/10.1080/10618600.2019.1648271)
- Chaegeun Song, Zhong Zheng, Bing Li, and Lingzhou Xue (2025) use pairwise vector fusion to collapse categorical levels during regression fitting. [*Collapsing Categories for Regression with Mixed Predictors*](https://arxiv.org/abs/2511.06542)

The Structured Linear implementation is distributed under the [BSD 3-Clause license](https://github.com/lcrmorin/structured-linear/blob/main/LICENSE).
