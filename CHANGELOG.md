# Changelog

## 0.3.3

- Preserve the target array device for fitted class labels when `Pliable`
  handles binary classification with mixed Array API backends. Predictions
  stay on the feature device.

## 0.3.2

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

- Support NumPy string targets with Array API feature arrays in
  `PliableClassifier`. Class labels stay in NumPy and scores and
  probabilities stay on the feature device.
- Highlight the category groupers and document their methodological
  references in the README.

## 0.3.0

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

- Add category-fusion regression and binary classification, with learned
  category groups, effect tables, regularization paths, and a German Credit benchmark.
- Add prediction contributions for all eight estimators and fitted effect
  tables for data-shared lasso.
- Support native Array API numerical kernels across all four estimator
  families. PyTorch fit, prediction, and grid-search checks passed on CUDA
  in float32 and float64 and on Apple Silicon MPS in float32.
- Advertise scikit-learn's `array_api_support` tag for the two pliable
  estimators. The other six retain `False` pending broader conformance.
- Export fitted scoring equations as dictionaries and SQL. Document
  fitted pipeline persistence with joblib.
- Require Python 3.11 or newer. The scikit-learn minimum remains 1.6.
