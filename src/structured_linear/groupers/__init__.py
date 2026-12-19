"""Category grouping before fitting a downstream model."""

from ._gaussian import group_categories
from ._profile import group_response_profiles
from ._transformers import GaussianCategoryGrouper, ResponseProfileGrouper

__all__ = [
    "GaussianCategoryGrouper",
    "ResponseProfileGrouper",
    "group_categories",
    "group_response_profiles",
]
