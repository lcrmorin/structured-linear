"""Indexed stability inputs must refer to the same training rows."""

import numpy as np
import pytest

from structured_linear import ConditionalEffectGrouper, Pliable


@pytest.fixture(params=["grouper", "pliable"])
def training(request):
    pd = pytest.importorskip("pandas")
    index = pd.Index(np.arange(120) + 10, name="filing")
    X = pd.DataFrame(
        {
            "value": np.tile(np.linspace(-2, 2, 30), 4),
            "sector": np.repeat(list("ABCD"), 30),
        },
        index=index,
    )
    y = X["value"] * np.where(X["sector"] < "C", 1, -1)
    groups = pd.Series(np.repeat(np.arange(60), 2), index=index, name="company")
    options = dict(groups=groups, n_resamples=3, random_state=5)
    if request.param == "grouper":
        model = ConditionalEffectGrouper(n_groups=2, category_feature="sector")
        model.fit(X, y)
    else:
        model = Pliable(
            category_feature="sector", slope_groups={"value": 2}, alpha=0.01
        )
        weights = pd.Series(np.linspace(1, 2, len(X)), index=index)
        model.fit(X, y, sample_weight=weights)
        options.update(by="value", sample_weight=weights)
    return model, X, y, options


def test_stability_rejects_reordered_rows_before_bootstrap(training):
    model, X, y, options = training
    with pytest.raises(ValueError, match="same order"):
        model.stability_report(X.iloc[::-1], y, **options)
    with pytest.raises(ValueError, match="same order"):
        model.stability_report(X, y.iloc[::-1], **options)
    for name in ("groups", "sample_weight"):
        if name in options:
            shuffled = {**options, name: options[name].iloc[::-1]}
            with pytest.raises(ValueError, match="same order"):
                model.stability_report(X, y, **shuffled)


def test_stability_distinguishes_filing_indices_from_repeated_entities(training):
    model, X, y, options = training
    report = model.stability_report(X, y, **options)
    assert report["n_successful"] == options["n_resamples"]
    arrays = {
        key: np.asarray(v) if hasattr(v, "to_numpy") else v
        for key, v in options.items()
    }
    np.testing.assert_equal(report, model.stability_report(X, y.to_numpy(), **arrays))

    for invalid in [X.index.to_numpy() // 2, [None, *X.index[1:]]]:
        with pytest.raises(ValueError, match="unique, nonmissing"):
            model.stability_report(X.set_axis(invalid), y.to_numpy(), **arrays)
