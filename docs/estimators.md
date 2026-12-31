# Estimator guide

Start here to check what each estimator expects before building a pipeline. The family pages explain the penalties and fitted effects in more detail.

[GroupedModel](segmentation.md) fits an independent estimator per group.
It takes its task and scoring methods from the supplied estimator.
The table below compares the four structured penalties.

Each penalty family has a regressor and a binary classifier. Regressors predict in target
units. Classifiers expose `decision_function` for log odds and `predict_proba`
with columns ordered by `classes_`. All estimators support scikit-learn's
`get_params`, `set_params`, and cloning.

| Capability | Pliable lasso | Fused scorecards | Data-shared lasso | Category fusion |
| --- | --- | --- | --- | --- |
| Model-specific input | Numeric modifiers or one nominal feature | Ordered numeric bin codes | Segment label column | One nominal segment column |
| Penalty strength | `alpha >= 0` | `alpha > 0` | `alpha > 0` | `alpha > 0` |
| Sample weights | Both estimators | Both estimators | Both estimators | Both estimators |
| Intercept | On by default, configurable | Always fitted | Always fitted | Always fitted and fused in full or intercepts mode |
| Reuse a solution | Optional warm start for numeric modifiers | Warm starts within a requested penalty path | No | No |
| Main fitted effects | `coef_`, `interaction_coef_` | `bin_scores_`, `score_table()` | `shared_coef_`, `segment_deviations_`, `segment_coef_` | `coef_`, `intercept_`, `cluster_labels_` |

## Choose a model and task

Use `Pliable()`, `FusedScorecard()`, `DataSharedLasso()`, or
`CategoryFusion()` from `structured_linear`. Each accepts the model
family's existing constructor parameters.

- With `task="auto"` (the default), a two-class target identified by
  scikit-learn as binary selects classification. Continuous numeric targets,
  numeric targets with more than two distinct values, and constant numeric
  targets select regression. Multiclass string targets raise an error.
  When sample weights are supplied, only positive-weight rows determine
  the automatic task and the fitted classes.
- Choose `task="classification"` for stratified cross-validation,
  classifier-aware scoring, or other tools that need to identify the task
  before fitting. Choose `task="regression"` for a numeric response with
  two possible values when you want regression.
- In automatic mode, `task_` records the selected task and `estimator_`
  exposes fitted coefficients and family-specific methods. The common
  prediction methods are available on the automatic estimator. When you
  choose the task explicitly, you receive the concrete scikit-learn class
  with its original parameter names and fitted attributes.

With automatic task inference, shared settings can be tuned by their usual
names. Use `{"model__alpha": [0.01, 0.1]}` in a `GridSearchCV` parameter grid
when the pipeline's estimator step is named `model`. Setting a shared
parameter updates both task templates. You can also set task-specific values
with names such as `regressor__alpha` or `classifier__alpha` on the model.
Use one form per parameter in a single call. Set an explicit task or choose
the splitter and scoring metric explicitly when using cross-validation.

## From model score to prediction

Each family computes a score $\eta(x)$ from a row after preprocessing.
For a **regressor**, the score is the prediction: $\hat y=\eta(x)$.
For a **classifier**, the score is the log odds of `classes_[1]`. Convert it
to a probability with the logistic function:

$$
p_1(x)=\frac{1}{1+\exp[-\eta(x)]},\qquad
p_0(x)=1-p_1(x).
$$

`decision_function` returns $\eta$ and `predict_proba` returns
$[p_0,p_1]$ in `classes_` order. `predict` returns `classes_[1]` when
$\eta>0$ and `classes_[0]` otherwise (including ties).

### What the models minimize

For the four penalty families, the fitted parameters minimize $\sum_i w_i\,\ell(y_i,\eta_i)+\alpha P$.
Here $P$ is the family-specific penalty, and $w_i$ is the supplied sample
weight divided by the sum of the weights (or $1/n$ by default). For categorical Pliable add the optional ridge penalty on level offsets. The following losses apply per observation.

$$
\begin{aligned}
\ell_{\mathrm{reg}}(y,\eta)&=\tfrac12(y-\eta)^2,\\
\ell_{\mathrm{clf}}(y,\eta)&=\log(1+\exp(\eta))-y\eta.
\end{aligned}
$$

In the classification formula, $y=1$ means `classes_[1]` and $y=0$ means
`classes_[0]`, whatever the original labels were.

## Preprocessing and regularization

- **Pliable lasso.** Scale continuous predictors and modifiers upstream when their units differ. Pass a single raw categorical modifier with `category_feature`, or supply numeric modifier columns via `modifier_features`. Scaling changes the penalty applied to interaction effects.
- **Fused scorecards.** Bin continuous inputs upstream, then pass the ordered codes directly. Column scaling is unnecessary. Declare `bin_order` when numeric sort order differs from the intended order or when the binner can emit codes absent from the fit.
- **Data-shared lasso.** Scale continuous predictors upstream and pass the segment column through unchanged. The segment label selects a coefficient vector. Keep its column at the position specified by `segment_feature`.
- **[Category fusion](category-fusion.md).** Scale numeric predictors upstream and pass the nominal segment column through unchanged. Set `fusion_mode` to share full equations, slopes, or intercepts. Center predictors at the same reference across categories when comparing intercepts.

Fit preprocessing within each training fold, typically using a pipeline.
Tune `alpha` separately for each estimator on your chosen metric. The same
numeric value has a different effect across penalties. `max_iter` and `tol`
control each family's solver, whose stopping criteria differ.

## Choose a penalty strength

1. Start with ordinary linear or logistic regression as a reference. Put
   scaling and binning inside the cross-validation pipeline.
2. Try a logarithmic grid of `alpha` values, for example
   `[0.0001, 0.001, 0.01, 0.1, 1.0]`. Treat this as a starting range,
   not a universal default: predictor scale and the penalty family matter.
3. Compare held-out log loss for classification or mean squared error for
   regression. Also track what you want to simplify: nonzero interactions,
   merged scorecard bands, segment deviations, or distinct equations.
4. If several candidates give similar validation scores, inspect the
   simpler fit before picking one. Refit on the training data and use a
   separate test set for the final comparison.

See the [API reference](api.md) for family-specific controls, and the
[category-fusion example](category-fusion.md#fit-a-regularization-path)
for an example of changing `alpha` and counting equations.

All four penalty families expose `fit_path` on the automatic and explicit
interfaces. Inspect every candidate with [`path_table`](model-tools.md),
including its validation loss and convergence status. For a fitted
`FusedScorecard`, call `score_table()` directly to inspect bin effects.
Validation scores use one contribution per row even for weighted fits.

## Check the fit and prediction inputs

| Model | Check before fitting | Check before predicting |
| --- | --- | --- |
| Pliable lasso | Verify the modifier columns and scale continuous inputs when units differ. | Reuse the fitted numeric encoding and column order. |
| Fused scorecards | Declare the intended order if numeric bin codes sort differently. | Reuse the training binner. A bin needs to be observed or declared in the fitted order. |
| Data-shared lasso | Keep the segment label in the designated column when scaling other features. | Unseen segments use the shared equation. |
| Category fusion | Confirm enough information is available per category to estimate the equation. Read `converged_` and compare the groups at nearby penalties. | Supply a known category and the same numeric predictor scale. |

Use [premerging](groupers.md) if the category map must be available before fitting
the prediction model. In either workflow, use validation loss to assess
prediction and inspect group membership separately when recovery is the goal.

## Sample weights

The four penalty families accept a finite, nonnegative scalar or one weight per
training row via `fit(X, y, sample_weight=weights)`. At least one row must
have positive weight. The loss is averaged by total weight, so multiplying
every weight by the same positive constant leaves the objective unchanged.
The penalty strength `alpha` keeps the same meaning.

Zero-weight rows contribute no loss. Fused scorecards also exclude them
when inferring the bin order. Data-shared lasso and category fusion exclude
them when discovering segments. For binary classification, both classes need
positive total weight.

For example, with metadata routing disabled, pass weights to the named
model step as `pipeline.fit(X, y, model__sample_weight=weights)`.
This weights the estimator's loss. The category groupers learn from unweighted
training rows. Categorical Pliable drops zero-weight rows before learning
the map. `GroupedModel.fit` does not accept `sample_weight`.

## Explain individual predictions

Use `model.predict_contributions(X)` to get an array with one row per
observation. The first column is the intercept. Each subsequent column
is an additive contribution in input-column order.

| Family | Contribution columns after the intercept |
| --- | --- |
| Pliable lasso | One per input feature. Interaction terms are assigned to the predictor whose slope the modifier changes. |
| Fused scorecards | One per input feature, containing the fitted effect of its bin. |
| Data-shared lasso | One per numeric predictor. An unseen segment uses the shared slopes. |
| Category fusion | One per numeric predictor. Each row uses the fitted equation for its segment. |

For the two segment models, the segment column selects the equation and
is omitted from the output. Contributions sum to the regression prediction
or the classifier's log odds, up to floating-point precision. They describe
the fitted equation and depend on the preprocessing applied to its inputs.

### Reconstruct a classifier score

This fused scorecard uses one ordered bin column. Pandas is optional and
labels the output for inspection.

```python
import numpy as np
import pandas as pd
from scipy.special import expit
from structured_linear import FusedScorecardClassifier

X = pd.DataFrame({"duration_bin": [0, 0, 0, 1, 1, 1]})
y = [0, 0, 1, 0, 1, 1]
model = FusedScorecardClassifier(alpha=0.01).fit(X, y)

parts = pd.DataFrame(
    model.predict_contributions(X),
    index=X.index,
    columns=["intercept", *model.feature_names_in_],
)
log_odds = parts.sum(axis=1)
np.testing.assert_allclose(log_odds, model.decision_function(X))
np.testing.assert_allclose(expit(log_odds), model.predict_proba(X)[:, 1])
print(parts.drop_duplicates())
```

For a fitted pipeline, transform the inputs through its preprocessing steps before
calling `predict_contributions` on the final estimator. Label the contributions
using the transformed feature order. For classifiers, sum the contributions
before applying the logistic function to obtain the probability of `classes_[1]`.

## Pliable lasso

[PliableRegressor and PliableClassifier](pliable.md)

## Fused scorecards

[FusedScorecardRegressor and FusedScorecardClassifier](fused.md)

## Data-shared lasso

[DataSharedLassoRegressor and DataSharedLassoClassifier](data-shared.md)

## Category fusion

[CategoryFusionRegressor and CategoryFusionClassifier](category-fusion.md)

## Array API and grid search

The eight original numeric estimators can run with scikit-learn's
`config_context(array_api_dispatch=True)` and `GridSearchCV` on
`array-api-strict` CPU arrays. The tests use integer `cv` and default scoring.
See the [pliable example](pliable.md#experimental-array-api-inputs) for setup.

All four families use native Array API numerical kernels on numeric
Array API inputs. Fused scorecards and data-shared lasso apply their
design products without materializing an expanded feature matrix.
Category fusion uses the CPU for segment and cluster metadata. Use
numeric or boolean class labels and numeric segment codes with Array
API arrays.

The numeric Pliable estimators advertise `array_api_support=True`. The other six
retain `False` pending broader upstream conformance.

### PyTorch hardware verification

| Estimator family | NVIDIA CUDA | Apple Silicon MPS |
| --- | --- | --- |
| Pliable lasso | float32 and float64 | float32 |
| Category fusion | float32 and float64 | float32 |
| Fused scorecards | float32 and float64 | float32 |
| Data-shared lasso | float32 and float64 | float32 |

Each listed configuration passed fit and prediction checks and
`GridSearchCV` parity against NumPy for both estimators in the family.
The [PyTorch conformance tests](https://github.com/lcrmorin/structured-linear/blob/main/tests/test_structured_torch.py)
can be rerun with `-k cuda` on a CUDA machine. On Apple Silicon, run the
tests with PyTorch CPU fallback disabled:

```bash
SCIPY_ARRAY_API=1 PYTORCH_ENABLE_MPS_FALLBACK=0 \
  python -m pytest -v tests/test_pliable_torch.py tests/test_structured_torch.py -k mps
```
