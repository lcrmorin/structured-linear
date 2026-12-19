"""Structured linear regression and classification estimators."""

from .models import (
    CategoryFusionClassifier,
    CategoryFusionRegressor,
    DataSharedLassoClassifier,
    DataSharedLassoRegressor,
    FusedScorecardClassifier,
    FusedScorecardRegressor,
    PliableClassifier,
    PliableRegressor,
)

__version__ = "0.3.0"
__all__ = [
    "CategoryFusionClassifier",
    "CategoryFusionRegressor",
    "DataSharedLassoClassifier",
    "DataSharedLassoRegressor",
    "FusedScorecardClassifier",
    "FusedScorecardRegressor",
    "PliableClassifier",
    "PliableRegressor",
]
