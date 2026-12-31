"""Structured regression and classification estimators."""

from .._category_fusion import CategoryFusionClassifier, CategoryFusionRegressor
from .._fused import FusedScorecardClassifier, FusedScorecardRegressor
from .._pliable import PliableClassifier, PliableRegressor
from .._shared import DataSharedLassoClassifier, DataSharedLassoRegressor

from ._factories import (
    CategoryFusion,
    DataSharedLasso,
    FusedScorecard,
    Pliable,
    category_fusion,
    data_shared_lasso,
    fused_scorecard,
    pliable,
)

from ._grouped import GroupedModel
from ._spline import Spline

__all__ = [
    "GroupedModel",
    "CategoryFusion",
    "DataSharedLasso",
    "FusedScorecard",
    "Pliable",
    "Spline",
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
