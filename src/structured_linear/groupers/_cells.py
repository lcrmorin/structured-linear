"""Discovery-only numerical preprocessing and deterministic joint cells."""

import numpy as np


class JointCells:
    def __init__(self, max_cells=16, min_leaf_rows=50):
        self.max_cells = max_cells
        self.minimum = min_leaf_rows

    def fit(self, x):
        raw = np.asarray(x, float)
        finite = np.isfinite(raw)
        clean = np.where(finite, raw, np.nan)
        self.missing_columns = np.flatnonzero(~finite.all(axis=0))
        self.median = np.array(
            [
                np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0
                for col in clean.T
            ]
        )
        filled = np.where(finite, raw, self.median)
        q = np.quantile(filled, [0.25, 0.75], axis=0)
        self.scale = q[1] - q[0]
        self.scale[self.scale == 0] = 1.0
        a = self.transform(raw)
        self.nodes = {0: None}
        leaves = {0: np.arange(len(a))}
        blocked = set()
        serial = 0
        while len(leaves) < self.max_cells:
            available = sorted(
                (v for v in leaves if v not in blocked),
                key=lambda v: (-len(leaves[v]), v),
            )
            if not available:
                break
            node = available[0]
            ix = leaves[node]
            part = a[ix]
            dims = sorted(
                range(a.shape[1]), key=lambda j: (-float(np.var(part[:, j])), j)
            )
            choice = None
            for j in dims:
                values = np.unique(part[:, j])
                if len(values) < 2:
                    continue
                cuts = values[:-1] + (values[1:] - values[:-1]) / 2
                nleft = np.searchsorted(np.sort(part[:, j]), cuts, side="right")
                cuts = cuts[(nleft >= self.minimum) & (len(ix) - nleft >= self.minimum)]
                if len(cuts):
                    median = np.median(part[:, j])
                    threshold = min(cuts, key=lambda v: (abs(v - median), v))
                    choice = (j, threshold)
                    break
            if choice is None:
                blocked.add(node)
                continue
            j, t = choice
            left, right = serial + 1, serial + 2
            serial += 2
            mask = a[ix, j] <= t
            leaves[left] = ix[mask]
            leaves[right] = ix[~mask]
            del leaves[node]
            self.nodes[node] = (j, float(t), left, right)
            self.nodes[left] = self.nodes[right] = None
        self.leaf_ids = {v: i for i, v in enumerate(sorted(leaves))}
        return self

    def transform(self, x):
        raw = np.asarray(x, float)
        missing = ~np.isfinite(raw)
        numeric = (np.where(missing, self.median, raw) - self.median) / self.scale
        return np.column_stack(
            [numeric, missing[:, self.missing_columns].astype(float)]
        )

    def predict(self, x):
        a = self.transform(x)
        out = np.empty(len(a), int)

        def walk(node, ix):
            split = self.nodes[node]
            if split is None:
                out[ix] = self.leaf_ids[node]
                return
            j, t, left, right = split
            keep = a[ix, j] <= t
            walk(left, ix[keep])
            walk(right, ix[~keep])

        walk(0, np.arange(len(a)))
        return out


def tables(categories, cells, y, n_categories, n_cells):
    ix = np.asarray(categories) * n_cells + np.asarray(cells)
    n = np.bincount(ix, minlength=n_categories * n_cells).reshape(n_categories, n_cells)
    s = np.bincount(ix, weights=y, minlength=n_categories * n_cells).reshape(
        n_categories, n_cells
    )
    return n, s
