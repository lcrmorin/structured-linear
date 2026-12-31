"""Check row alignment across indexed inputs without depending on pandas."""

import numpy as np


def _check_order(*vectors):
    """Check pandas indexes when present, without requiring pandas."""
    first = None
    for v in vectors:
        index = getattr(v, "index", None)
        if hasattr(index, "equals"):
            missing = (
                index.hasnans
                if index.nlevels == 1
                else any(np.any(code < 0) for code in index.codes)
            )
            if not index.is_unique or missing:
                raise ValueError("Use unique, nonmissing row IDs as the index.")
            if first is not None and not first.equals(index):
                raise ValueError(
                    "Indexes must identify the same rows in the same order."
                )
            first = index
