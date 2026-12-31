"""Structured linear regression and classification estimators."""

from .evaluation import calibration_table, compare_models, monitor, plot_calibration
from .groupers import (
    ConditionalEffectGrouper,
    FixedGrouper,
    GaussianCategoryGrouper,
    ResponseProfileGrouper,
)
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

__version__ = "0.3.3"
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
    "load_maps",
    "monitor",
    "plot_calibration",
    "save_maps",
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
