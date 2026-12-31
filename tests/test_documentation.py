"""Run complete public examples against the installed package in a clean directory."""

import re
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize(
    "page",
    [
        "getting-started",
        "reusing-groups",
        "model-tools",
        "evaluation",
        "sector-workflow",
    ],
)
def test_documented_workflow(page, tmp_path, monkeypatch):
    # Select a non-interactive canvas before any example creates a figure.
    pytest.importorskip("matplotlib").use("Agg")
    plt = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.chdir(tmp_path)
    source = Path(__file__).resolve().parents[1] / "docs" / f"{page}.md"
    blocks = re.findall(
        r"^```python\n(.*?)^```$", source.read_text(encoding="utf-8"), re.M | re.S
    )
    assert blocks
    scope = {}
    try:
        for i, block in enumerate(blocks, 1):
            exec(compile(block, f"{source} (example {i})", "exec"), scope)
    finally:
        plt.close("all")

    if page == "sector-workflow":
        assert len(scope["Xtest"]) == 600
        assert len(scope["crossed"]) == 4
        assert scope["stability"]["n_failed"] == 0
        assert len(scope["history"]) == 3
        assert all(len(path) == 3 for path in scope["history"].values())
        for row in scope["results"]:
            assert row["count"] == 600 and row["events"] == 146
            assert np.isfinite([row["auc"], row["calibration_slope"]]).all()
