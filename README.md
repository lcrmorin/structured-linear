# Structured Linear

[![PyPI version](https://img.shields.io/pypi/v/structured-linear)](https://pypi.org/project/structured-linear/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://lcrmorin.github.io/structured-linear/getting-started/)
[![scikit-learn 1.6+](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikitlearn&logoColor=white)](https://lcrmorin.github.io/structured-linear/getting-started/)
[![Tests on main](https://github.com/lcrmorin/structured-linear/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/lcrmorin/structured-linear/actions/workflows/tests.yml?query=branch%3Amain)

Structured Linear provides category groupers and scikit-learn estimators for interpretable regression and binary classification. In lending, they can model effects that vary with loan characteristics, build scorecards from ordered bins, or share information across loan segments.

## AI assistance and review status

Much of Structured Linear's code, tests, and documentation was generated with
AI assistance. Releases undergo automated tests and installation checks. Human
review has been limited, and the implementation and statistical methods have
not received an in-depth independent review. Validate the package on your own
data before relying on it for consequential decisions.

## Models and groupers

| What you want to do | Entry point |
| --- | --- |
| Fit predictor slopes that vary with selected modifiers | `Pliable()` |
| Build a scorecard that can merge adjacent bins | `FusedScorecard()` |
| Fit shared slopes with sparse segment-specific adjustments | `DataSharedLasso()` |
| Fuse equations or selected effects across unordered categories | `CategoryFusion()` |
| Learn a category map by sharing selected Gaussian coefficients | `GaussianCategoryGrouper` |
| Learn a category map from continuous or binary response profiles | `ResponseProfileGrouper` |

## Install

Install the [PyPI distribution](https://pypi.org/project/structured-linear/) with pip. The current source requires Python 3.11+ and scikit-learn 1.6+.

```bash
python -m pip install structured-linear
```

To try unreleased changes, install from GitHub `main`:

```bash
python -m pip install "structured-linear @ git+https://github.com/lcrmorin/structured-linear.git@main"
```

The Python import name is `structured_linear`.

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
tool needs the task before fitting. [Model interface and task detection](docs/estimators.md#choose-a-model-and-task)

## Groupers

Import either grouper from `structured_linear` to learn a reusable category map
before fitting a downstream model.

| Grouper | Use it to |
| --- | --- |
| `GaussianCategoryGrouper` | Share full linear equations, slopes only, or intercepts only across categories. |
| `ResponseProfileGrouper` | Group categories with similar continuous or binary response profiles in common predictor cells. |

Both transformers learn inside each training fold when used in a scikit-learn
pipeline. After fitting, `category_map_` gives the mapping and `grouping_report_`
gives category counts, merge costs, and any overlap constraints that stopped
merging. Response-profile grouping uses the same `task="auto"`,
`"regression"`, and `"classification"` options as the model entry points.
Gaussian grouping uses regression. Fit either grouper and read `category_map_`
when you only need the map. [Grouping guide](docs/groupers.md) · [Worked pipeline example](docs/grouping-pipeline-example.md) · [References](#references)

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

For cross-validation, fit scaling or binning inside each training fold. Pliable estimators take numeric modifier columns. Fused scorecards take ordered bin codes. Data-shared estimators take a designated segment column and use the shared fit for an unseen segment.

- [Save and export](docs/model-export.md)
- [API reference](https://lcrmorin.github.io/structured-linear/api/)
- [Estimator guide and preprocessing](https://lcrmorin.github.io/structured-linear/estimators/)
- [Data-shared lasso on German Credit](https://lcrmorin.github.io/structured-linear/data-shared-example/)
- [Fused scorecard walkthrough](https://lcrmorin.github.io/structured-linear/fused-example/)
- [Category fusion guide](https://lcrmorin.github.io/structured-linear/category-fusion/)
- [Classifier benchmark](https://lcrmorin.github.io/structured-linear/benchmark/)

## When not to use it

Start with ordinary linear or logistic regression if a single equation is
enough. Use Structured Linear when the structure itself matters: fewer
scorecard bands, shared equations, or an explanation of how effects change
across groups. The German Credit benchmark does not establish a predictive
advantage over simpler models.

## Hardware compatibility

[![NVIDIA CUDA float32 and float64](https://img.shields.io/badge/NVIDIA%20CUDA-float32%20%7C%20float64-237B2D)](https://lcrmorin.github.io/structured-linear/estimators/#pytorch-hardware-verification)
[![Apple MPS float32](https://img.shields.io/badge/Apple%20MPS-float32-555555)](https://lcrmorin.github.io/structured-linear/estimators/#pytorch-hardware-verification)

The badges link to tested PyTorch configurations, not continuous CI.
CUDA and Apple Silicon MPS checks are run on demand. Only the two Pliable
estimators advertise scikit-learn's `array_api_support` tag; the other six
have tested native paths but do not advertise that tag.

## Install or build from source

From a checkout of the repository, run `python -m pip install .`. To build a wheel and source distribution in `dist/`, run the following commands.

```bash
python -m pip install build
python -m build
```

## References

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
