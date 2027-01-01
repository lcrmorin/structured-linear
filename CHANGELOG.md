# Version history

## 0.5.1

1 January 2027 · [PyPI](https://pypi.org/project/structured-linear/0.5.1/)

- Set minimum training counts, fractions and binary event counts in
  `JointGroups` with `min_group_size`, `min_group_fraction` and
  `min_group_events`. Inspect the final group sizes, event counts and
  number of rows reassigned in the support report.

## 0.5.0

1 January 2027 · [PyPI](https://pypi.org/project/structured-linear/0.5.0/)

- Learn one map for several slopes or spline curves with `JointGroups`.
  Control each variable's weight, constrain pairwise effect differences
  and inspect the cost of each merge by predictor.
- Partition numeric predictors into supervised regions with
  `MultivariateBinner`. Inspect the rules, counts and target summaries
  and reuse the bins in scikit-learn pipelines.
- Learn consensus partitions for Pliable slopes and entire spline blocks
  with `ConsensusGroups`, or combine complete maps with `consensus_map`.
- Compare paired development folds with `cross_validate_models` and
  `select_by_cv`. Report predictive loss, effective degrees of freedom and
  agreement between category maps.
- Identify separating variables in binary models with
  `separation_diagnostics` and named warnings on unavailable refits.
- Compare fixed structures on unweighted training rows using
  `information_criteria` and `compare_information_criteria`. Report Gaussian
  and Bernoulli log likelihoods, model rank, AIC, AICc and BIC.
- Inspect shrinkage with `effective_degrees_of_freedom` and an approximate
  effective-DF AIC for supported fits. Reports explain unavailable estimates
  and exclude the cost of learning partitions and tuning penalties.
- Add a model selection guide covering splines, equality constraints,
  independent equations and validation on separate rows.

## 0.4.1

1 January 2027 · [PyPI](https://pypi.org/project/structured-linear/0.4.1/)

- Use the native logistic regularization parameter in `ConditionalEffectGrouper`
  on scikit-learn 1.10 and later. This avoids the deprecation warning for
  `C` and preserves the same penalty on older versions.

## 0.4.0

31 December 2026 · [PyPI](https://pypi.org/project/structured-linear/0.4.0/)

Fit a separate model per group, or share selected slopes and curves
across categories. Existing model families and estimator classes keep
their import paths.

### Groupers and maps

- Add `ConditionalEffectGrouper` for regression and binary classification.
  Compare full predictions, centered effects or scores at a common anchor
  using ridge or logistic pilot models.
- Apply known partitions with `FixedGrouper` without requiring a target.
- Save and restore several predictor maps in one versioned JSON file
  with `save_maps` and `load_maps`. Optionally include grouping reports and
  the policy for unseen categories. Read existing single-map JSON files
  with `load_mapping`.
- Inspect how often pairs of labels stay together under resampling.
  Bootstrap rows or whole entities and count failed draws.

### Models

- Fit independent equations with `GroupedModel`. Learn groups within each
  training fold, require sufficient samples and class counts, and optionally
  use a pooled fallback for small groups or unseen labels.
- Fit `Pliable` with a nominal modifier and choose category, group or shared
  intercepts. Shrink baseline differences with `intercept_penalty` and allow
  the shared equation to score unseen labels.
- Use `slope_groups` to learn a partition per predictor or per block of
  predictors. Inspect `slope_maps_`, `slope_reports_` and `effect_table()`.
- Fit centered cubic `Spline` terms within categorical `Pliable`. Each curve
  has one map across its basis terms and a shared missing-value effect.
  Inspect equations with `formula` and `effect_curve`, or draw labeled curves
  and training ranges with `plot_effect` and the optional `plot` extra.

### Inspection and evaluation

- Inspect training support, entity counts and evaluation metrics by
  category, predictor map or combination of maps. Refit preprocessing and
  maps from the original rows when checking Pliable stability.
- Inspect independent penalty paths, summaries, convergence diagnostics,
  coefficients, memberships and validation scores across penalty families.
  Call `score_table` directly on the automatic scorecard interface.
- Compare fixed predictions on matched rows, overall and by group, with
  paired intervals. Inspect calibration and monitor category shifts.
- Add a [worked comparison on simulated accounts](https://lcrmorin.github.io/structured-linear/sector-workflow/)
  and a [French insolvency example](https://lcrmorin.github.io/structured-linear/sector-splines/) with group
  memberships, fitted curves and calibration.

### Fixes and compatibility

- Ignore zero-weight rows in automatic task detection. If the remaining
  target has two distinct numeric values, set `task="regression"` to
  keep a regression fit.
- Reuse compatible warm starts in numeric `Pliable`. Keep the last successful
  grouper fit intact after a failed refit.
- Check pandas row alignment before resampling in supervised grouper
  and categorical Pliable stability reports.
- Omit unused spline missingness flags from Gaussian grouping while keeping
  them in the scoring basis. Correct the grouping pipeline example to use
  the one-hot columns as modifiers.
- Convert numeric Array API fits to host values for scoring export. Support
  categorical Pliable equations with linear inputs. SQL export rejects
  mixtures of text and numeric segment labels.
- Use `save_model` for fitted spline transformations. The version-1 scoring
  dictionary and SQL exporter cannot represent spline bases.
- Load saved joblib models in their original environment. Cross-version
  compatibility is not guaranteed. Deployment bundles check package and
  dependency versions by default. Before replacing a deployed model,
  compare predictions on representative inputs, including rare categories
  and supported fallbacks.

## 0.3.3

20 December 2026 · [PyPI](https://pypi.org/project/structured-linear/0.3.3/)

- Preserve the target array device for fitted class labels when `Pliable`
  handles binary classification with mixed Array API backends. Predictions
  stay on the feature device.

## 0.3.2

19 December 2026 · [PyPI](https://pypi.org/project/structured-linear/0.3.2/)

- Allow automatic estimators to tune shared settings by their usual parameter
  names in scikit-learn parameter grids.
- Add category and merge tables for fitted groupers, plus a worked example
  covering training, tuning, unseen categories and deployment.
- Document AI assistance and the scope of human review.
- Add one PascalCase entry point per model family with automatic task
  detection and an explicit task override. Existing estimator class imports remain available.
- Give response-profile grouping the same task names and automatic detection
  as the model entry points. Accept binary string labels and retain the
  legacy `kind` argument. Gaussian grouping continues to use regression.
- Expose both category grouper constructors at the package root and present
  them alongside the model families in the README and documentation.

## 0.3.1

19 December 2026 · [PyPI](https://pypi.org/project/structured-linear/0.3.1/)

- Support NumPy string targets with Array API feature arrays in
  `PliableClassifier`. Class labels stay in NumPy and scores and
  probabilities stay on the feature device.
- Highlight the category groupers and document their methodological
  references in the README.

## 0.3.0

19 December 2026 · [PyPI](https://pypi.org/project/structured-linear/0.3.0/)

- Add slopes-only and intercepts-only penalty modes to category-fusion
  regression and binary classification. Full-equation fusion remains the
  default.
- Add Gaussian and response-profile category groupers, including
  scikit-learn transformers for learning category maps within training folds.
  The transformers support configurable unseen-category handling and provide
  fitted reports with counts, merge costs, and overlap diagnostics.
- Expose the estimators through `structured_linear.models` and the groupers
  through `structured_linear.groupers`. Existing estimator imports remain
  available.
- Save and reload category maps and grouping reports as JSON and fitted
  Python models with joblib.
- Add local deployment bundles for fitted grouping pipelines, with input
  schema validation, dependency version checks, and standalone map and
  report files inside the bundle.
- Expand the documentation for grouping, pipeline use, persistence,
  estimator selection, and scoring export.

## 0.2.0

26 November 2026 · [PyPI](https://pypi.org/project/structured-linear/0.2.0/)

- Add category-fusion regression and binary classification, with learned
  category groups, effect tables, regularization paths, and a German Credit benchmark.
- Add prediction contributions for all eight estimators and fitted effect
  tables for data-shared lasso.
- Build sparse scorecard matrices directly and avoid unnecessary copies
  of weighted rows and segment predictors.
- Support native Array API numerical kernels across all four estimator
  families. PyTorch fit, prediction, and grid-search checks passed on CUDA
  in float32 and float64 and on Apple Silicon MPS in float32.
- Advertise scikit-learn's `array_api_support` tag for the two pliable
  estimators. The other six retain `False` pending broader conformance.
- Export fitted scoring equations as dictionaries and SQL. Document
  fitted pipeline persistence with joblib.
- Require Python 3.11 or newer. The scikit-learn minimum remains 1.6.

## 0.1.0

22 November 2026 · [PyPI](https://pypi.org/project/structured-linear/0.1.0/)

- Introduce six scikit-learn estimators for regression and binary
  classification, all with sample weights.
- Use pliable lasso to vary predictor effects with modifiers, fused
  scorecards to share scores across neighboring bins, and data-shared
  lasso to fit a common equation with segment-specific deviations.
