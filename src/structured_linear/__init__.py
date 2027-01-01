"""Structured linear regression and classification estimators."""

from .evaluation import calibration_table, compare_models, monitor, plot_calibration
from .groupers import (
    ConditionalEffectGrouper,
    FixedGrouper,
    GaussianCategoryGrouper,
    ResponseProfileGrouper,
)
from .inspection import fit_path, path_table, plot_coefficients, plot_groups, summary
from .models import (
    CategoryFusion,
    CategoryFusionClassifier,
    CategoryFusionRegressor,
    DataSharedLasso,
    DataSharedLassoClassifier,
    DataSharedLassoRegressor,
    FusedScorecard,
    GroupedModel,
    FusedScorecardClassifier,
    FusedScorecardRegressor,
    Pliable,
    PliableClassifier,
    PliableRegressor,
    Spline,
    category_fusion,
    data_shared_lasso,
    fused_scorecard,
    pliable,
)

from .persistence import load_maps, save_maps

__version__ = "0.4.1"
__all__ = [
    "CategoryFusion",
    "DataSharedLasso",
    "FusedScorecard",
    "ConditionalEffectGrouper",
    "FixedGrouper",
    "GroupedModel",
    "GaussianCategoryGrouper",
    "Pliable",
    "Spline",
    "ResponseProfileGrouper",
    "calibration_table",
    "compare_models",
    "fit_path",
    "load_maps",
    "monitor",
    "path_table",
    "plot_calibration",
    "plot_coefficients",
    "plot_groups",
    "save_maps",
    "summary",
    "category_fusion",
    "data_shared_lasso",
    "fused_scorecard",
    "pliable",
    "CategoryFusionClassifier",
    "CategoryFusionRegressor",
    "DataSharedLassoClassifier",
    "DataSharedLassoRegressor",
    "FusedScorecardClassifier",
    "FusedScorecardRegressor",
    "PliableClassifier",
    "PliableRegressor",
]
