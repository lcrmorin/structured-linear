"""Shared allocation checks for dense training-design diagnostics."""


def check_size(n, p):
    """Bound the dense design and factorization workspaces before allocation."""
    if max(int(n) * int(p), int(p) ** 2) > 60_000_000:
        raise ValueError(
            "Information criteria require a dense design and factorization. "
            "Reduce the number of terms or groups before evaluating these data."
        )
