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
        "model-selection",
        "multivariate",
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
        r"^```python\n(.*?)^```$",
        source.read_text(encoding="utf-8"),
        re.MULTILINE | re.DOTALL,
    )
    assert blocks
    scope = {}
    try:
        for i, block in enumerate(blocks, 1):
            exec(compile(block, f"{source} (example {i})", "exec"), scope)  # noqa: S102 - run this repository’s examples
    finally:
        plt.close("all")

    if page == "model-selection":
        assert [row["rank"] for row in scope["rows"]] == [7, 12, 18]
        assert scope["rows"][-1]["delta_bic"] == 0
        assert scope["winner"] == "two curves"
        assert scope["local"]["effective_df"] == pytest.approx(13.25, abs=0.01)
        assert len(scope["p"]) == 300
        assert len(scope["result"]["folds"]) == 20
        assert scope["choice"]["selected"] in ("two curves", "consensus")
        assert scope["diagnosis"]["status"] == "quasi"
        assert scope["diagnosis"]["terms"][0]["support"] == 6
        assert len(scope["loss_gaps"]) == 5 and max(scope["loss_gaps"]) < 0
        assert all(scope["same_group"])
        for name, expected in zip(
            ("linear", "shared curve", "two curves"), (0.642, 0.600, 0.500)
        ):
            scores = scope["oof"][name]
            assert scores.shape == (900,) and np.isfinite(scores).all()
            assert scope["log_loss"](scope["yt"], scores) == pytest.approx(
                expected, abs=0.0005
            )
    if page == "multivariate":
        for key, groups, costs in (
            ("turnover_first", ["AB", "CD"], [0, 0.25]),
            ("autonomy_first", ["AC", "BD"], [0.25, 0]),
            ("constrained", ["AC", "BD"], [0.75, 0]),
        ):
            report = scope[key].slope_reports_["turnover"]
            assert report["groups"] == [list(g) for g in groups]
            assert [v["cost"] for v in report["variables"]] == pytest.approx(costs)
        bins = scope["binner"].bin_table()
        assert [b["count"] for b in bins] == [6, 6, 24]
        assert [b["mean_target"] for b in bins] == [9, 5, 1]
        assert [c["threshold"] for c in bins[0]["conditions"]] == [2.5, 3.5]
    if page == "sector-workflow":
        assert len(scope["Xtest"]) == 600
        assert len(scope["crossed"]) == 4
        assert scope["stability"]["n_failed"] == 0
        assert len(scope["history"]) == 3
        assert all(len(path) == 3 for path in scope["history"].values())
        for row in scope["results"]:
            assert row["count"] == 600 and row["events"] == 146
            assert np.isfinite([row["auc"], row["calibration_slope"]]).all()


def test_consensus_examples(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "sector": np.tile(list("ABCDEF"), 50),
            "turnover": rng.normal(size=300),
            "liquidity": rng.normal(size=300),
        }
    )
    scope = {"X_train": X, "y_train": rng.normal(size=len(X))}
    docs = Path(__file__).resolve().parents[1] / "docs"
    for page, heading in [
        ("groupers", "Combine maps into a consensus"),
        ("pliable", "Consensus grouping"),
    ]:
        text = (docs / f"{page}.md").read_text(encoding="utf-8")
        section = text.split("## " + heading + "\n", 1)[1].split("\n## ", 1)[0]
        (block,) = re.findall(
            r"^```python\n(.*?)^```$", section, re.MULTILINE | re.DOTALL
        )
        exec(compile(block, page, "exec"), scope)  # noqa: S102 - run this repository’s examples
    assert scope["mapping"] == {"A": 0, "B": 0, "C": 1, "D": 1}
    maps = scope["model"].slope_maps_
    assert len(set(maps["turnover"].values())) == 3
    assert len(set(maps["liquidity"].values())) == 1
