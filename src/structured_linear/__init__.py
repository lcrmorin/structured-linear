"""Structured linear regression and classification estimators."""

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
    FusedScorecardClassifier,
    FusedScorecardRegressor,
    Pliable,
    PliableClassifier,
    PliableRegressor,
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
    "GaussianCategoryGrouper",
    "Pliable",
    "ResponseProfileGrouper",
    "load_maps",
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
