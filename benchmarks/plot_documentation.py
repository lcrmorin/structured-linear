"""Rebuild guide plots from equations, documented tables and saved fold metrics.

Run python benchmarks/plot_documentation.py with NumPy and Matplotlib installed.
This script reads aggregate results only. It never fits a model or downloads data.
"""

import csv
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
INK, TEAL, ORANGE, BLUE, PURPLE = "#19364b", "#00776f", "#bf510d", "#2866a3", "#84529b"
COLORS = (TEAL, ORANGE, BLUE, PURPLE)
LINES = ("-", "--", "-.", ":")
GRID = "#dce7ea"


def table_rows(page, header):
    """Read the specific published table so labels and coefficients stay aligned."""
    entries = (DOCS / page).read_text(encoding="utf-8").split(header, 1)[1]
    for line in entries.splitlines()[2:]:
        if not line.startswith("|"):
            break
        yield [s.strip() for s in line.strip("|").split("|")]


def save(fig, name):
    fig.savefig(DOCS / f"{name}.png", dpi=165, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def matrix(ax, cells, selected, columns, rows):
    """Use text as well as color to identify each cell."""
    ax.imshow(selected, aspect="auto", cmap="GnBu", vmin=-0.08, vmax=1.15)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    ax.set_xticks(np.arange(len(columns) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(rows) - 1) + 0.5, minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=3)
    for (i, j), value in np.ndenumerate(cells):
        ax.text(
            j,
            i,
            value,
            ha="center",
            va="center",
            weight="bold",
            color="white" if selected[i, j] > 0.65 else INK,
        )


def grouping_modes():
    x = np.array([-1, 0, 1])
    scores = np.array([x, x + 2, -x, 0.5 + 0.5 * x])
    pairs = list(combinations(range(4), 2))
    distances = []
    for i, j in pairs:
        d = scores[i] - scores[j]
        distances.append([np.mean(d**2), np.var(d), d[1] ** 2])
    d = np.array(distances)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    for label, y, color, style in zip("ABCD", scores, COLORS, LINES):
        left.plot(x, y, color=color, ls=style, lw=2.7, label=label)
    left.set(xlabel="Predictor", ylabel="Pilot score", xticks=x, ylim=(-1.2, 3.2))
    left.grid(color=GRID)
    left.legend(ncol=2, loc="upper left", frameon=False, columnspacing=1)
    closest = d == d.min(axis=0)
    labels = [
        [f"{v:.2f}" + (" ∗" if hit else "") for v, hit in zip(row, mask)]
        for row, mask in zip(d, closest)
    ]
    matrix(
        right,
        labels,
        closest.astype(float),
        ["Full", "Slopes", "Intercepts"],
        ["ABCD"[i] + "ABCD"[j] for i, j in pairs],
    )
    right.set_xlabel("∗  Smallest squared distance", labelpad=10)
    save(fig, "grouping-modes")


def segmentation():
    rows = list(table_rows("segmentation.md", "| Label | Joint intercept |"))
    assert [r[0] for r in rows] == list("ABCD")
    coefs = np.array([[float(v.replace("−", "-")) for v in r[1:]] for r in rows])
    x = np.linspace(-1.5, 1.5, 101)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True, layout="constrained")
    for ax, title, offset, labels in zip(
        axes,
        ["Independent group models", "Pliable with category intercepts"],
        [2, 0],
        [{0: "A, B", 2: "C, D"}, dict(enumerate("ABCD"))],
    ):
        ax.set_title(title, loc="left")
        ax.axvline(0, color=GRID)
        ax.axhline(0, color=GRID)
        for i, label in labels.items():
            b, slope = coefs[i, offset : offset + 2]
            ax.plot(x, b + slope * x, ls=LINES[i], color=COLORS[i], lw=2.7)
            ax.scatter(0, b, color=COLORS[i], s=34, zorder=3)
            ax.text(
                1.59,
                b + 1.5 * slope,
                label,
                color=COLORS[i],
                va="center",
                weight="bold",
            )
        ax.set(
            xlabel="Predictor",
            xlim=(-1.55, 2.05),
            xticks=[-1.5, 0, 1.5],
            ylim=(-3.15, 2.6),
        )
    axes[0].set_ylabel("Fitted log odds")
    save(fig, "segmentation-lines")


def crossed_maps():
    maps = {"Turnover": {}, "Financial autonomy": {}}
    for variable, group, labels, *_ in table_rows(
        "sector-splines.md", "| Variable | Group | NAF sections |"
    ):
        maps[variable][group] = set(labels.split(", "))
    turnover, autonomy = maps.values()
    groups = ["G1", "G2", "G3"]
    cells = [[turnover[row] & autonomy[col] for col in groups] for row in groups]
    counts = np.array([[len(cell) for cell in row] for row in cells])
    assert counts.sum() == 20 and np.count_nonzero(counts) == 8
    labels = [[", ".join(sorted(cell)) or "—" for cell in row] for row in cells]
    fig, ax = plt.subplots(figsize=(8, 3.25), layout="constrained")
    matrix(ax, labels, counts / counts.max(), groups, groups)
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Financial autonomy", weight="bold", labelpad=12)
    ax.set_ylabel("Turnover", weight="bold", labelpad=10)
    save(fig, "crossed-sector-maps")


def calibration():
    p = np.linspace(0.001, 0.999, 300)
    logit = np.log(p / (1 - p))
    fig, axes = plt.subplots(
        1, 2, figsize=(8.8, 3.6), layout="constrained", sharey=True
    )
    for ax, title, a, slope, color in zip(
        axes, ["Level shift", "Excess spread"], [-0.7, 0], [1, 0.55], [TEAL, ORANGE]
    ):
        q = 1 / (1 + np.exp(-a - slope * logit))
        ax.plot(p, p, color=INK, ls="--", label="Ideal")
        ax.plot(p, q, color=color, lw=3, label=f"Intercept {a:g}, slope {slope:g}")
        ax.set_title(title, loc="left")
        ax.set(xlabel="Predicted probability", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper left", frameon=False, fontsize=10)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Event probability")
    save(fig, "calibration-shapes")


def fold_losses():
    with (HERE / "classification-results.csv").open(encoding="utf-8") as file:
        loss = {
            (r["dataset"], int(r["fold"]), r["model"]): float(r["log_loss"])
            for r in csv.DictReader(file)
        }
    datasets = ["german_credit", "stepwise", "segment_slopes", "varying_slopes"]
    models = ["fused", "data_shared", "pliable"]
    fig, ax = plt.subplots(figsize=(9, 3.9), layout="constrained")
    ax.axvline(0, color=INK, lw=1.2)
    for i, (model, label) in enumerate(
        zip(models, ["Fused scorecard", "Data-shared", "Pliable"])
    ):
        differences = np.array(
            [
                [loss[d, k, model] - loss[d, k, "ridge"] for k in range(5)]
                for d in datasets
            ]
        )
        y = np.arange(4)[::-1] + (1 - i) * 0.21
        ax.hlines(
            y, differences.min(axis=1), differences.max(axis=1), color=COLORS[i], lw=1.6
        )
        ax.scatter(
            differences.mean(axis=1),
            y,
            marker="osD"[i],
            color=COLORS[i],
            s=55,
            edgecolor="white",
            zorder=3,
            label=label,
        )
    ax.set_yticks(
        range(3, -1, -1),
        ["German Credit", "Stepwise effects", "Segment slopes", "Varying slopes"],
    )
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, ncol=3, fontsize=11
    )
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Log loss minus ridge log loss     (lower is better)")
    save(fig, "benchmark-fold-differences")


def opening_rates():
    # Unadjusted aggregate means from the first-filing comparison, in percent.
    models = ["Shared", "Selective", "Fully grouped"]
    rates = np.array([[1.061, 1.063, 1.064], [0.837, 0.837, 0.829]])
    observed = [100 * 761 / 70536, 100 * 1350 / 219402]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained", sharey=True)
    for ax, title, estimates, actual in zip(
        axes, ["Validation", "Test"], rates, observed
    ):
        ax.set_title(f"{title}   ·   observed {actual:.3f}%", loc="left")
        ax.axvline(actual, ls="--", color=INK, lw=1.5)
        for i, value in enumerate(estimates):
            ax.plot([actual, value], [i, i], lw=2, color=COLORS[i])
            ax.scatter(value, i, color=COLORS[i], marker="osD"[i], s=60, zorder=3)
            ax.text(
                value - 0.025 if value < actual else value + 0.025,
                i,
                f"{value:.3f}%",
                ha="right" if value < actual else "left",
                va="center",
                color=INK,
            )
        ax.set(xlim=(0.55, 1.13), ylim=(2.55, -0.55), xlabel="Mean predicted rate")
        ax.set_yticks(range(3), models)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    save(fig, "bodacc-opening-rates")


def shared_slope():
    # Rounded slopes from the synthetic example. Subtract the common intercept.
    x = np.linspace(-2, 2, 51)
    fig, ax = plt.subplots(figsize=(7.8, 3.4), layout="constrained")
    ax.axhline(0, color=GRID)
    ax.axvline(0, color=GRID)
    ax.plot(x, 2 * x, ls="--", color=BLUE, lw=2.6, label="Shared slope  2.00")
    ax.plot(x, 4.94 * x, color=TEAL, lw=2.6, label="Segment B  4.94")
    ax.plot([1, 1], [2, 4.94], color=ORANGE, lw=3, marker="o")
    ax.text(1.09, 3.65, "+2.94", color=ORANGE, weight="bold", va="center")
    ax.set(xlabel="Predictor", ylabel="Prediction minus intercept")
    ax.legend(loc="upper left", frameon=False)
    save(fig, "data-shared-slope")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.size": 11.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.axisbelow": True,
            "xtick.color": INK,
            "ytick.color": INK,
            **{
                f"axes.spines.{side}": False
                for side in ("left", "right", "top", "bottom")
            },
        }
    )
    grouping_modes()
    segmentation()
    crossed_maps()
    calibration()
    fold_losses()
    opening_rates()
    shared_slope()
