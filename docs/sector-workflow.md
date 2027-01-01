# Which sector curves need their own groups?

A sector can share its turnover curve with one set of peers and its financial
autonomy curve with another. This example compares three ways of sharing
curves while keeping a separate intercept for each sector.

The data are simulated. The example uses the same four kinds of predictors
as the [French accounts study](sector-splines.md), with more frequent events
so the workflow fits in a short example. These results describe the simulation.

Install the plotting extra and pandas, then run the Python blocks in order.

```bash
python -m pip install "structured-linear[plot]==0.5.0" pandas
```

## Simulate accounts

Use one row per company. The first 1,800 companies form the training set,
the next 600 form the validation set, and the final 600 are held out.
The company ID stays in the index. The outcome generator gives sectors
A, B and C one response to turnover, and D, E and F another. For autonomy,
A, C and E share a response. Liquidity and operating margin have common effects.

```python
from copy import deepcopy
import numpy as np
import pandas as pd
from scipy.special import expit
from structured_linear import Pliable, Spline, path_table

rng = np.random.default_rng(42)
n = 3000
sector = rng.integers(0, 6, n)
size, cash, margin, equity = rng.normal(size=(4, n))
X = pd.DataFrame({
    "turnover": 100_000 * np.exp(size),
    "liquidity": np.exp(0.5 * cash),
    "ebe": 0.08 + 0.12 * margin,
    "autonomy": expit(equity),
    "section": np.array(list("ABCDEF"))[sector],
}, index=pd.Index(np.arange(n), name="company"))
eta = (-1.6 + 0.16 * (sector - 2.5)
       + np.where(sector < 3, -1.6, 0.7) * np.tanh(size)
       + np.where(sector % 2 == 0, -1.3, 0.5) * np.tanh(equity)
       - 0.4 * cash - 0.5 * margin)
y = pd.Series(rng.binomial(1, expit(eta)), index=X.index)
X.loc[rng.random(n) < 0.1, "ebe"] = np.nan

Xt, Xv = X.iloc[:1800], X.iloc[1800:2400]
yt, yv = y.iloc[:1800], y.iloc[1800:2400]
```

## Choose penalties on validation rows

Every spline term for a variable follows the same map. A missing-value
indicator remains shared. With two groups, each group learns a deviation
from the common curve. A penalty can shrink those deviations to zero,
so the number of groups alone does not measure the size of the difference.

| Model | Turnover | Liquidity | EBE margin | Autonomy |
| --- | --- | --- | --- | --- |
| Shared | Common | Common | Common | Common |
| Selective | 2 groups | Common | Common | 2 groups |
| Fully grouped | 2 groups | 2 groups | 2 groups | 2 groups |

Each candidate learns its knots, mappings and coefficients on training
rows. Within each design choose the converged candidate with the lowest
validation log loss. The grid runs from stronger to weaker penalties,
so ties favor the stronger penalty.

```python
splines = {
    "turnover": Spline(asinh_scale=100_000),
    "liquidity": Spline(), "ebe": Spline(), "autonomy": Spline(),
}
designs = {
    "Shared": {},
    "Selective": {"turnover": 2, "autonomy": 2},
    "Fully grouped": {key: 2 for key in splines},
}
models, history = {}, {}
for name, spec in designs.items():
    template = Pliable(
        task="classification", category_feature="section",
        intercepts="category", intercept_penalty=1 / len(Xt),
        handle_unknown="shared", splines=splines, slope_groups=spec,
        max_iter=8000,
    )
    path = template.fit_path(Xt, yt, alphas=[0.02, 0.005, 0.001])
    history[name] = path_table(path, Xv, yv)
    eligible = [r for r in history[name] if r["convergence"]["converged"]]
    if not eligible:
        raise RuntimeError(f"No candidate converged for {name}")
    best = min(eligible, key=lambda r: r["validation_loss"])
    models[name] = next(m for m in path if m.alpha == best["alpha"])
    print(name, best["alpha"], round(best["validation_loss"], 4))

locked = {k: deepcopy(m.slope_maps_) for k, m in models.items()}
```

All nine candidates converged. The validation log losses are shown below.
The selective design has the lowest validation loss, narrowly ahead of
the fully grouped design. We keep all three designs for the planned
comparison.

| Model | α = 0.02 | α = 0.005 | α = 0.001 |
| --- | ---: | ---: | ---: |
| Shared | **0.5227** | 0.5255 | 0.5285 |
| Selective | 0.4976 | **0.4889** | 0.4953 |
| Fully grouped | 0.4976 | **0.4899** | 0.5016 |

## Inspect the selective model

Read the group members before interpreting an equation. Group 0 is a
local identifier within one variable and fit. The same number on another
variable can stand for a different set of sectors.

```python
model = models["Selective"]
for feature in ["turnover", "autonomy"]:
    for row in model.group_table(by=feature):
        print(feature, row["group"], sorted(row["categories"]),
              row["count"], row["events"])

crossed = model.group_table(by=["turnover", "autonomy"])
print("Observed intersections", len(crossed))
print(model.formula("A", precision=3))
print(model.summary()["complexity"])
```

The selective fit recovered both simulated partitions on the training
set. The two maps produce four distinct combinations of turnover and
autonomy effects.

| Curve | Group | Sectors | Companies | Events |
| --- | ---: | --- | ---: | ---: |
| Turnover | 0 | A, B, C | 888 | 179 |
| Turnover | 1 | D, E, F | 912 | 228 |
| Autonomy | 0 | A, C, E | 911 | 201 |
| Autonomy | 1 | B, D, F | 889 | 206 |

For complete measurements, the fitted log odds for sector $s$ are

$$
\eta_s=b_s+f_{g_T(s)}(T)+f_L(L)+f_M(M)+f_{g_A(s)}(A).
$$

Here $T,L,M,A$ denote turnover, liquidity, EBE margin and autonomy.
For example, sectors A and B have their own intercepts, the same
turnover curve and different autonomy curves. At the training medians
the curves contribute zero, so the intercept gives the log odds at
that common reference. A missing measurement contributes its shared
missing-value coefficient in place of its centered curve.

## Check stability on training data

Refit from the original rows. Ten draws illustrate how to read the
report. For a substantive analysis use enough draws for the required
precision and check the number of successful joint observations.
Resample whole companies with `groups=` when they appear repeatedly.

```python
stability = model.stability_report(
    Xt, yt, by="turnover", n_resamples=10, random_state=17
)
i, j = [stability["categories"].index(c) for c in ("A", "B")]
print("A and B", stability["co_membership"][i, j],
      "joint draws", stability["joint_counts"][i, j],
      "failed draws", stability["n_failed"])
```

A and B were both present and grouped together in all ten successful
draws. This checks stability at fixed settings. It leaves out uncertainty
from choosing a penalty or the number of groups.

## Compare the locked models

Only now read the test outcomes. Each company receives a score from
each selected model. The same bootstrap draws are used for each model.
For binary outcomes the calibration intercept measures the overall
log-odds correction at slope one. The slope is estimated separately
with a free intercept. Their ideal values are zero and one.

```python
from structured_linear import compare_models, monitor

Xtest, ytest = X.iloc[2400:], y.iloc[2400:]
scores = {
    name: pd.Series(m.predict_proba(Xtest)[:, 1], index=Xtest.index)
    for name, m in models.items()
}
results = compare_models(
    ytest, scores, reference="Shared", n_resamples=200, random_state=12
)
columns = ["model", "events", "auc", "log_loss", "brier",
           "calibration_intercept", "calibration_slope"]
print(pd.DataFrame(results)[columns].round(4).to_string(index=False))
print("Selective minus shared AUC", results[1]["intervals"]["auc"])

by_sector = compare_models(ytest, scores, by=Xtest["section"])
by_turnover = model.performance_table(Xtest, ytest, by="turnover")
print("Sector comparisons", len(by_sector))
print([(r["count"], r["events"], r["auc"]) for r in by_turnover])
shift = monitor(Xt["section"], Xtest["section"])
print("Unseen sectors", shift["unseen_count"])
assert all(m.slope_maps_ == locked[k] for k, m in models.items())
```

There are 146 events among the 600 test companies. The scores below
use the original model probabilities without recalibration.

| Model | AUC | Log loss | Brier | Calibration intercept | Slope |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 0.6636 | 0.5199 | 0.1705 | 0.0791 | 1.0677 |
| Selective | 0.7250 | 0.4897 | 0.1593 | 0.0743 | 0.8922 |
| Fully grouped | 0.7249 | 0.4900 | 0.1593 | 0.0718 | 0.8850 |

The selective fit gained 0.0614 AUC over shared curves. The illustrative
paired 95% interval was 0.0235 to 0.1025, conditional on these fits.
Grouping the other two curves added little in this simulation. Both
grouped designs had calibration slopes below one, suggesting that their
scores were somewhat too spread out. The positive intercepts suggest
slight overall underprediction.

## Read the fitted curves

```python
import matplotlib.pyplot as plt
from structured_linear import plot_calibration

fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
a, b, c, d = axes.flat
for ax, name in [(a, "turnover"), (b, "autonomy")]:
    labels = {r["group"]: ", ".join(sorted(r["categories"]))
              for r in model.group_table(by=name)}
    model.plot_effect(name, ax=ax, show_support=True, group_labels=labels)
    ax.margins(y=0.16)
    ax.axhline(0, color="0.7", ls=":", zorder=0)
    ax.legend(loc="upper right", fontsize=9)
a.set(xscale="log", xlabel="Turnover", title="Turnover curves")
b.set(xlabel="Financial autonomy", title="Autonomy curves")
model.plot_coefficients(feature="intercept", ax=c)
c.set(title="Sector intercepts", xlabel="Log odds at the reference values")
for label, prob in scores.items():
    plot_calibration(ytest, prob, n_bins=6, ax=d, label=label, show_counts=False)
d.set(title="Test calibration", xlim=(0, 0.62), ylim=(0, 0.62))
d.legend(loc="upper left", fontsize=9)
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(ax.get_title(), loc="left", fontweight="bold", color="#163d48")
    ax.set_title("")
plt.show()
```

![Fitted effects for the two sector partitions, sector intercepts and test calibration](sector-workflow.png)

The horizontal bars below the curves span observed training values within
the displayed range. They show little about density, so interpret bends
near an endpoint cautiously. In the calibration panel, each dot represents
a score bin. A point above the diagonal indicates more events than the
mean predicted probability implies.

## Save the groups and the fitted equation

A map lets another model reuse a partition. A complete Python fit
retains coefficients, knots, intercepts and the scoring policy. Load
model files only from a trusted source in a compatible environment.
The temporary directory deletes the demonstration files on exit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from structured_linear import save_maps, load_maps
from structured_linear.persistence import save_model, load_model

with TemporaryDirectory() as tmp:
    maps_path = Path(tmp) / "groups.json"
    fit_path = Path(tmp) / "model.joblib"
    save_maps(model.slope_maps_, maps_path, reports=model.slope_reports_,
              handle_unknown=model.handle_unknown)
    maps, info = load_maps(maps_path, return_metadata=True)
    assert maps == locked["Selective"]
    assert info["handle_unknown"] == "shared"
    save_model(model, fit_path)
    restored = load_model(fit_path)
    np.testing.assert_allclose(
        restored.predict_proba(Xtest)[:, 1], scores["Selective"]
    )
```

See [model inspection](model-tools.md), [group diagnostics](group-diagnostics.md)
and [paired comparisons](evaluation.md) for other tasks and reporting options.
