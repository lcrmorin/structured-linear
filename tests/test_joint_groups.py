"""Joint slope partitions with variable weights and pairwise effect limits."""

from itertools import product

import numpy as np
import pytest
from sklearn.base import clone

from structured_linear import JointGroups, Pliable, Spline, load_maps, save_maps


def _crossed():
    # Orthogonal, standardized predictors in every category. The first
    # slope separates AB from CD, the second separates AC from BD.
    grid = np.tile(list(product((-1, 1), repeat=2)), (8, 1))
    X = np.empty((4 * len(grid), 3), dtype=object)
    X[:, :2] = np.tile(grid, (4, 1))
    X[:, 2] = np.repeat(list("ABCD"), len(grid))
    return X, np.asarray(X[:, 0], float), np.asarray(X[:, 1], float)


def _target(X, x, z):
    return 8 * np.where(X[:, 2] < "C", x, -x) + np.where(
        np.isin(X[:, 2], ["A", "C"]), z, -z
    )


def _groups(fit):
    mapping = fit.slope_maps_[0]
    assert mapping == fit.slope_maps_[1]
    return {
        frozenset(c for c, k in mapping.items() if k == g) for g in mapping.values()
    }


def _partition(*groups):
    return {frozenset(group) for group in groups}


def test_joint_weights_control_crossed_partition_and_costs(tmp_path):
    X, x, z = _crossed()
    y = _target(X, x, z)
    first = Pliable(
        category_feature=2, slope_groups={(0, 1): JointGroups(2, weights=(3, 1))}
    ).fit(X, y)
    assert _groups(first) == _partition("AB", "CD")

    # Reverse the tuple. The second feature now wins despite the eightfold
    # difference in the original outcome scale of the two effects.
    model = Pliable(
        category_feature=2, slope_groups={(1, 0): JointGroups(2, weights=(3, 1))}
    )
    fit = clone(model).fit(X, y)
    assert not hasattr(model, "slope_maps_")
    assert _groups(fit) == _partition("AC", "BD")
    report = fit.slope_reports_[0]
    assert report == fit.slope_reports_[1]
    assert report["predictors"] == [1, 0]
    variables = report["variables"]
    assert [v["predictor"] for v in variables] == [1, 0]
    assert [v["weight"] for v in variables] == pytest.approx([0.75, 0.25])
    assert [v["max_difference"] for v in variables] == [None, None]
    # Ridge with alpha=1 on 32 observations shrinks each slope by 32/33.
    assert [v["largest_difference"] for v in variables] == pytest.approx(
        [0, 16 * 32 / 33]
    )
    assert [v["within_fraction"] for v in variables] == pytest.approx([0, 1])
    merges = report["merges"]
    assert len(merges) == 2
    for merge in merges:
        assert sum(merge["cost_by_predictor"]) == pytest.approx(merge["cost"])
    contributions = np.sum([m["cost_by_predictor"] for m in merges], axis=0)
    np.testing.assert_allclose(contributions, [0, 0.25], atol=1e-12)
    np.testing.assert_allclose(contributions, [v["cost"] for v in variables])

    path = tmp_path / "joint.json"
    save_maps(fit.slope_maps_, path, reports=fit.slope_reports_)
    maps, reports = load_maps(path, return_reports=True)
    assert maps == fit.slope_maps_
    assert reports[0]["variables"] == variables


def test_cap_constrains_even_a_zero_weight_variable():
    X, x, z = _crossed()
    spec = JointGroups(2, weights=(0, 1), max_difference=(0.5, None))
    fit = Pliable(category_feature=2, slope_groups={(1, 0): spec}).fit(
        X, _target(X, x, z)
    )
    assert _groups(fit) == _partition("AC", "BD")
    variables = fit.slope_reports_[0]["variables"]
    assert [v["max_difference"] for v in variables] == [0.5, None]
    assert variables[0]["largest_difference"] <= 0.5
    assert variables[1]["largest_difference"] > 0.5


def test_cap_checks_original_pairs_even_when_centroid_gap_is_small():
    X, x, z = _crossed()
    y = np.repeat([0.0, 0.8, 1.8, 10.0], 32) * (x + z)
    # A and B merge first. The distance from their centroid to C is
    # 1.4 * 32/33 on each feature, but the A-C distance exceeds 1.5.
    strict = JointGroups(2, max_difference=1.5, on_infeasible="raise")
    with pytest.raises(ValueError, match="max_difference"):
        Pliable(category_feature=2, slope_groups={(0, 1): strict}).fit(X, y)
    stop = JointGroups(2, max_difference=1.5, on_infeasible="stop")
    fit = Pliable(category_feature=2, slope_groups={(0, 1): stop}).fit(X, y)
    assert _groups(fit) == _partition("AB", "C", "D")
    report = fit.slope_reports_[0]
    assert report["stop_reason"] == "max_difference"
    assert report["selected_group_count"] == 3
    for var in report["variables"]:
        assert var["weight"] == pytest.approx(0.5)
        assert var["max_difference"] == 1.5
        assert var["largest_difference"] == pytest.approx(0.8 * 32 / 33)


def test_binary_joint_spline_terms_follow_one_map_and_share_missing_flags():
    X, x, z = _crossed()
    sign_x = np.where(X[:, 2] < "C", x, -x)
    sign_z = np.where(np.isin(X[:, 2], ["A", "C"]), z, -z)
    # Balance tied responses in every cell.
    q = sign_x + sign_z
    y = np.where((q > 0) | ((q == 0) & (np.arange(len(q)) % 8 < 4)), "yes", "no")
    model = Pliable(
        category_feature=2,
        slope_groups={(0, 1): JointGroups(2, weights=(3, 1))},
        splines={0: Spline(n_knots=3), 1: Spline(n_knots=3)},
        alpha=0.01,
        intercept_penalty=0.01,
    ).fit(X, y)
    assert _groups(model) == _partition("AB", "CD")
    assert np.isfinite(model.predict_proba(X)).all()
    for row in model.effect_table():
        code = model.slope_maps_[0][row["category"]]
        expected = []
        for j in (0, 1):
            expected.extend([code] * (model.splines_[j].n_features_out_ - 1) + [0])
        assert row["slope_groups"] == expected


@pytest.mark.parametrize(
    "block,count,options",
    [
        (0, 2, {}),
        ((0,), 2, {}),
        ((0, 1), 1, {}),
        ((0, 1), True, {}),
        ((0, 1), 5, {}),
        ((0, 1), 2, {"weights": (1,)}),
        ((0, 1), 2, {"weights": (0, 0)}),
        ((0, 1), 2, {"weights": (-1, 2)}),
        ((0, 1), 2, {"weights": (np.inf, 1)}),
        ((0, 1), 2, {"weights": (1, np.nan)}),
        ((0, 1), 2, {"max_difference": -1}),
        ((0, 1), 2, {"max_difference": (None, -1)}),
        ((0, 1), 2, {"max_difference": (None,)}),
        ((0, 1), 2, {"max_difference": (1, np.nan)}),
        ((0, 1), 2, {"on_infeasible": "ignore"}),
    ],
)
def test_invalid_joint_groups(block, count, options):
    X, x, z = _crossed()
    with pytest.raises((TypeError, ValueError)):
        setting = JointGroups(count, **options)
        Pliable(category_feature=2, slope_groups={block: setting}).fit(
            X, _target(X, x, z)
        )


def test_three_predictors_keep_constant_effect_and_relearn_in_each_fold():
    from sklearn.model_selection import KFold

    from structured_linear import cross_validate_models

    X, x, z = _crossed()
    data = np.column_stack((X, np.ones(len(X))))
    y = _target(X, x, z)
    template = Pliable(
        category_feature=2,
        slope_groups={(3, 0, 1): JointGroups(2, weights=(2, 1, 3))},
    )
    fit = clone(template).fit(data, y)
    assert fit.slope_maps_[3] == fit.slope_maps_[0] == fit.slope_maps_[1]
    constant = fit.slope_reports_[3]["variables"][0]
    assert constant["dispersion"] == constant["cost"] == 0
    assert _groups(fit) == _partition("AC", "BD")
    folds = list(KFold(3, shuffle=True, random_state=19).split(data))
    result = cross_validate_models({"joint": template}, data, y, cv=folds)
    assert result["selected"] == "joint"
    for row, (train, hold) in zip(result["folds"], folds):
        direct = clone(template).fit(data[train], y[train])
        assert row["maps"] == direct.slope_maps_
        np.testing.assert_allclose(
            result["oof"]["joint"][hold], direct.predict(data[hold])
        )
