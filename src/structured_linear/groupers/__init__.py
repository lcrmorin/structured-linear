"""Category grouping before fitting a downstream model."""

from ._conditional import ConditionalEffectGrouper, group_conditional_effects
from ._fixed import FixedGrouper
from ._gaussian import group_categories
from ._profile import group_response_profiles
from ._transformers import GaussianCategoryGrouper, ResponseProfileGrouper

__all__ = [
    "ConditionalEffectGrouper",
    "FixedGrouper",
    "GaussianCategoryGrouper",
    "ResponseProfileGrouper",
    "group_categories",
    "group_conditional_effects",
    "group_response_profiles",
]
