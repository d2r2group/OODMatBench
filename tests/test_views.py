"""Tests of `oodmatbench.views` (the tables behind the figures and the site), `palette` and
`periodic`, on the versioned `results/`."""

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from oodmatbench import palette, periodic, views
from oodmatbench.bootstrap import PT_GROUP
from oodmatbench.catalog import DATASETS, DUPLICATE_TEST_SETS, MODELS, SPLITS, is_ood
from oodmatbench.metadata import INPUTS
from oodmatbench.scoring import DEFAULT_OUT, INPUT_RATIO

ROOT = Path(__file__).resolve().parents[1]
RESULTS = views.Results(ROOT / DEFAULT_OUT)


@pytest.fixture(scope="module")
def lb() -> dict[str, Any]:
    return RESULTS.leaderboard


def test_colors_cover_catalog_and_are_distinct() -> None:
    assert set(palette.MODEL_COLORS) == set(MODELS)
    assert set(palette.SPLIT_COLORS) == set(SPLITS)
    for colors in (palette.MODEL_COLORS, palette.SPLIT_COLORS, palette.INPUT_COLORS):
        assert all(re.fullmatch(r"#[0-9A-F]{6}", c) for c in colors.values())
        assert len(set(colors.values())) == len(colors)
    assert set(palette.INPUT_COLORS) == set(INPUTS)
    assert set(palette.DATASET_MARKERS) == set(DATASETS)


def _lab(color: str) -> tuple[float, float, float]:
    """CIELAB (D65) of a `#RRGGBB` color."""
    rgb = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    m = ((0.4124, 0.3576, 0.1805), (0.2126, 0.7152, 0.0722), (0.0193, 0.1192, 0.9505))
    xyz = [sum(a * b for a, b in zip(row, lin, strict=True)) for row in m]
    white = (0.95047, 1.0, 1.08883)

    def f(t: float) -> float:
        return t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29

    fx, fy, fz = (f(v / w) for v, w in zip(xyz, white, strict=True))
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def test_model_colors_are_apart() -> None:
    """Catalog and fallback model colors are pairwise at least `MIN_DELTA_E` apart (CIE76)."""
    colors = [*palette.MODEL_COLORS.values(), *palette.FALLBACK_MODEL_COLORS]
    assert all(re.fullmatch(r"#[0-9A-F]{6}", c) for c in colors)
    for i, a in enumerate(colors):
        for b in colors[i + 1 :]:
            assert math.dist(_lab(a), _lab(b)) >= palette.MIN_DELTA_E, (a, b)


def test_model_colors_for_submissions() -> None:
    n = len(palette.FALLBACK_MODEL_COLORS)
    others = [f"M{i}" for i in range(n + 1)]
    colors = palette.model_colors(["CrabNet", *others])
    assert {k: colors[k] for k in palette.MODEL_COLORS} == palette.MODEL_COLORS
    assert [colors[m] for m in others[:n]] == list(palette.FALLBACK_MODEL_COLORS)
    assert colors[others[n]] == palette.FALLBACK_MODEL_COLORS[0]  # cycled
    assert palette.model_colors(list(MODELS)) == palette.MODEL_COLORS


def test_models_follow_catalog_and_tolerate_subsets(lb: dict[str, Any]) -> None:
    names = views.models(lb)
    assert names == [m for m in MODELS if m in names]
    sub = {**lb, "models": [m for m in lb["models"] if m["name"] != "CrabNet"]}
    assert "CrabNet" not in views.models(sub)
    extra = [{"name": "Zeta", "input": "composition"}, {"name": "Alpha", "input": "structure"}]
    names = views.models({**lb, "models": [*extra, *lb["models"]]})
    assert names[-2:] == ["Zeta", "Alpha"]  # after the catalog, composition first


def test_split_order_by_degradation(lb: dict[str, Any]) -> None:
    order = views.split_order(lb)
    assert order[0] == "random" and sorted(order) == sorted(SPLITS)
    diff = views.split_difficulty(lb)
    values = [diff[s] for s in order[1:]]
    assert values == sorted(values)
    # geometric mean over models of by_split degradation
    s = order[-1]
    rows = [r["degradation"] for r in lb["by_split"] if r["split"] == s]
    assert diff[s] == pytest.approx(math.exp(np.mean(np.log(rows))))


def test_split_order_synthetic() -> None:
    by_split = [
        {"model": m, "split": s, "degradation": None if s == "random" else d}
        for m in ("A", "B")
        for s, d in zip(SPLITS, [0, 3, 2, 2, 1.5, 1.2, 5, 4], strict=True)
    ]
    lb = {"splits": [{"name": s} for s in SPLITS], "by_split": by_split}
    # chemsys and sgnum tie at 2: catalog order (chemsys first)
    expected = ["random", "crystalsys", "pointgroup", "chemsys", "sgnum", "composition"]
    assert views.split_order(lb) == [*expected, "ptgroups", "elements"]
    lb["by_split"] = [r for r in by_split if r["split"] != "elements"]
    with pytest.raises(ValueError, match="elements"):
        views.split_order(lb)


def test_by_split_matches_leaderboard(lb: dict[str, Any]) -> None:
    deg = views.by_split(lb, "degradation")
    assert set(deg["split"]) == {s for s in SPLITS if is_ood(s)}  # random has none
    r2 = views.by_split(lb, "r2").set_index(["model", "split"])
    for r in lb["by_split"]:
        row = r2.loc[r["model"], r["split"]]
        assert (row["value"], row["lo"], row["hi"]) == (r["r2"], *r["ci"]["r2"])
    assert (deg["lo"] <= deg["value"]).all() and (deg["value"] <= deg["hi"]).all()


def test_aggregates_keep_empty_groups() -> None:
    agg = RESULTS.aggregates
    assert (agg.loc[agg["scope"] == "model", "group"] == "").all()


def test_input_table(lb: dict[str, Any]) -> None:
    t = views.input_table(RESULTS)
    groups = [s for s in SPLITS if is_ood(s)] + [views.ALL_OOD]
    assert set(t["group"]) == set(groups)
    ratio = t[t["metric"] == INPUT_RATIO]
    assert set(ratio["model"]) == {"composition/structure"} and len(ratio) == len(groups)
    # the group degradation is the geometric mean of its models' by_split means
    input_of = {m["name"]: m["input"] for m in lb["models"]}
    for kind in ("composition", "structure"):
        for s in groups[:-1]:
            vals = [
                r["degradation"]
                for r in lb["by_split"]
                if r["split"] == s and input_of[r["model"]] == kind
            ]
            est = t[(t["group"] == s) & (t["model"] == kind) & (t["metric"] == "degradation")]
            assert est["estimate"].item() == pytest.approx(math.exp(np.mean(np.log(vals))))
    # the ratio is composition / structure of the group estimates
    deg = t[t["metric"] == "degradation"].set_index(["group", "model"])["estimate"]
    for _, r in ratio.iterrows():
        g = r["group"]
        assert r["estimate"] == pytest.approx(deg[g, "composition"] / deg[g, "structure"])


def test_rank_and_tau_tables_match_results(lb: dict[str, Any]) -> None:
    ranks = views.rank_table(lb).set_index(["model", "group"])
    assert len(ranks) == len(lb["by_split"]) + len(lb["models"])
    for r in lb["by_split"]:
        row = ranks.loc[r["model"], r["split"]]
        assert (row["rank"], row["lo"], row["hi"]) == (r["rank"], *r["rank_ci"])
    for m in lb["models"]:
        assert ranks.loc[(m["name"], views.ALL_OOD), "rank"] == m["rank"]
    tau = views.tau_table(RESULTS)
    assert set(tau.index) == {s for s in SPLITS if is_ood(s)} | {views.ALL_OOD}
    assert ((tau["lo"] <= tau["estimate"]) & (tau["estimate"] <= tau["hi"])).all()
    # the point tau agrees with the leaderboard's ranks (no ties): concordant minus discordant
    rnd = {r["model"]: r["rank"] for r in lb["by_split"] if r["split"] == "random"}
    for split in tau.index[tau.index != views.ALL_OOD]:
        other = {r["model"]: r["rank"] for r in lb["by_split"] if r["split"] == split}
        names = list(rnd)
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
        agree = [np.sign(rnd[a] - rnd[b]) * np.sign(other[a] - other[b]) for a, b in pairs]
        assert tau.loc[split, "estimate"] == pytest.approx(sum(agree) / len(pairs))


def test_cell_degradation(lb: dict[str, Any]) -> None:
    cells = views.cell_degradation(lb).set_index(["dataset", "split"])
    expected = {(d, s) for d in DATASETS for s in SPLITS if is_ood(s)} - set(DUPLICATE_TEST_SETS)
    assert set(cells.index) == expected
    d, s = "mp_gap", "elements"
    vals = [r["test"]["degradation"] for r in lb["results"] if (r["dataset"], r["split"]) == (d, s)]
    assert cells.loc[(d, s), "value"] == pytest.approx(math.exp(np.mean(np.log(vals))))
    got = tuple(cells.loc[(d, s), ["lo", "hi", "n_models"]])
    assert got == (min(vals), max(vals), len(vals))


def test_by_dataset_matches_leaderboard(lb: dict[str, Any]) -> None:
    deg = views.by_dataset(lb, "degradation").set_index(["model", "dataset"])
    assert len(deg) == len(lb["by_dataset"])
    for r in lb["by_dataset"]:
        row = deg.loc[r["model"], r["dataset"]]
        assert (row["value"], row["lo"], row["hi"]) == (r["degradation"], *r["ci"]["degradation"])


def test_diagnostics_table_and_spearman() -> None:
    t = views.diagnostics_table(RESULTS)
    assert len(t) == len(views.cell_degradation(RESULTS.leaderboard))
    for col in views.DIAGNOSTICS:
        assert t[col].notna().all()
    x = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan])
    assert views.spearman(x, pd.Series([1, 4, 9, 16, 0.0])) == pytest.approx(1.0)
    assert views.spearman(x, pd.Series([4, 3, 2, 1, 0.0])) == pytest.approx(-1.0)


def test_val_test_runs_and_tau(lb: dict[str, Any]) -> None:
    runs = views.val_test_runs(lb)
    assert len(runs) == len([r for r in lb["results"] if r["duplicate_of"] is None])
    assert np.allclose(runs["ratio"], runs["test"] / runs["val"])
    assert views.kendall_tau(np.array([1, 2, 3.0]), np.array([1, 2, 3.0])) == 1.0
    assert views.kendall_tau(np.array([1, 2, 3.0]), np.array([3, 2, 1.0])) == -1.0
    assert math.isnan(views.kendall_tau(np.ones(3), np.array([1, 2, 3.0])))
    # one tie in x: tau_b = (2 - 0) / sqrt(2 * 3)
    assert views.kendall_tau(np.array([1, 1, 2.0]), np.array([1, 2, 3.0])) == pytest.approx(
        2 / math.sqrt(6)
    )
    tau = views.rank_agreement(runs)
    assert len(tau) == len(runs.groupby(["dataset", "split"]))
    assert tau["tau"].between(-1, 1).all()


def test_parity_panels(lb: dict[str, Any]) -> None:
    best = views.best_model(lb)
    assert next(m for m in lb["models"] if m["rank"] == 1)["name"] == best
    bins = views.parity_bins(RESULTS, "log_kvrh", "random", best)
    ext = views.parity_extent(RESULTS, "log_kvrh", "random", best)
    assert bins["count"].sum() + ext["n_outside"] == ext["n_test"]
    assert bins["x"].between(ext["lo"], ext["hi"]).all()
    with pytest.raises(ValueError, match="no parity extent"):
        views.parity_extent(RESULTS, "nope", "random", best)


def test_periodic_positions() -> None:
    pos = periodic.POSITIONS
    assert len(pos) == 103 and len(set(pos.values())) == 103
    assert pos["H"] == (0, 0) and pos["He"] == (0, 17) and pos["Fe"] == (3, 7)
    assert pos["Hf"] == (5, 3) and pos["La"] == (7, 2) and pos["Lr"] == (8, 16)
    assert periodic.is_f_block("Ce") and not periodic.is_f_block("Ba")


def test_element_maps() -> None:
    table = pd.DataFrame(
        {
            "split": ["random"] * 4 + ["elements"] * 4,
            "model": ["A", "A", "B", "B"] * 2,
            "element": ["Fe", "O"] * 4,
            "n_test": [20, 20, 20, 5, 20, 20, 20, 20],
            "mae": [1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 8.0, 4.0],
            "nmae": [0.1, 0.1, 0.2, 0.2, 0.2, 0.4, 0.8, 0.4],
        }
    )
    rnd = views.random_map(table, min_n=10)
    assert rnd.to_dict() == pytest.approx({"Fe": 0.15, "O": 0.1})  # B's O has too few
    delta = views.delta_map(table, "elements", min_n=10)
    assert delta["Fe"] == pytest.approx((1 + 2) / 2)  # log2 ratios 1 (A), 2 (B)
    assert delta["O"] == pytest.approx(2)  # only A
    ptg = views.held_out_elements(RESULTS, "mp_e_form", "ptgroups")
    groups = RESULTS.csv("held_out_groups").query("dataset == 'mp_e_form' and split == 'ptgroups'")
    assert {f"group{PT_GROUP[e]}" for e in ptg} == set(groups["group"])
    assert views.held_out_elements(RESULTS, "mp_e_form", "sgnum") == set()


def test_overfit_runs(lb: dict[str, Any]) -> None:
    runs = views.overfit_runs(RESULTS)
    train = RESULTS.csv("metrics_train")
    assert len(runs) == len(train) - len(DUPLICATE_TEST_SETS) * train["model"].nunique()
    assert np.allclose(runs["ratio"], runs["test"] / runs["train"])
    assert set(runs.loc[runs["source"] == "reported", "model"]) == {"AMMExpress"}


def test_matbench_table(lb: dict[str, Any]) -> None:
    t = views.matbench_table(RESULTS)
    assert len(t) == len(views.models(lb)) * len(DATASETS)
    assert list(t["dataset"].drop_duplicates()) == views.datasets(lb)
    assert np.allclose(t["ratio"], t["mae"] / t["published_mae"])


def test_duplicate_note() -> None:
    assert palette.duplicate_note("perovskites", "pointgroup", "sgnum") == (
        "† perovskites pointgroup: same test set as sgnum"
    )
    assert re.fullmatch(r"#[0-9A-F]{6}", palette.DUPLICATE_COLOR)


def test_held_out_groups() -> None:
    t = views.held_out_groups(RESULTS)
    stats = RESULTS.csv("split_stats").set_index(["dataset", "split"])
    rows: dict[tuple[str, str], dict[Any, Any]] = {
        (r["dataset"], r["split"]): r for r in t.to_dict("records")
    }
    assert set(rows) == {(d, s) for d in DATASETS for s in SPLITS if is_ood(s)}
    assert len(rows) == len(t)
    assert list(t["split"].drop_duplicates()) == views.split_order(RESULTS.leaderboard)[1:]
    for key, r in rows.items():
        assert r["n_groups"] == stats.loc[key, "n_held_out_groups"] == len(r["groups"])
        assert r["n_test"] == stats.loc[key, "n_test"]
        counts = [n for _, n in r["groups"]]
        assert counts == sorted(counts, reverse=True)
    assert rows["jdft2d", "ptgroups"]["groups"][0] == ("group 2", 43)
    # composition labels are text: sodium nitride `NaN` is not a missing value
    assert all(isinstance(g, str) for r in rows.values() for g, _ in r["groups"])


def test_element_table_and_maps_on_results() -> None:
    table = views.element_table(RESULTS, "mp_e_form")
    assert set(table["model"]) == set(views.models(RESULTS.leaderboard))
    rnd = views.random_map(table)
    assert (rnd > 0).all() and "O" in rnd.index
    delta = views.delta_map(table, "elements")
    assert np.isfinite(delta).all()


def test_few_group_cells() -> None:
    stats = RESULTS.csv("split_stats")
    cells = views.few_group_cells(RESULTS)
    assert len(cells) == 9  # CR8: 7 cells with one held-out group, 2 with two
    assert sum(c["n_groups"] == 1 for c in cells) == 7
    for c in cells:
        assert is_ood(c["split"]) and 1 <= c["n_groups"] <= views.FEW_GROUPS
        row = stats[(stats["dataset"] == c["dataset"]) & (stats["split"] == c["split"])]
        assert int(row["n_held_out_groups"].iloc[0]) == c["n_groups"]
    assert {"dataset": "perovskites", "split": "pointgroup", "n_groups": 1} in cells  # duplicate


def test_split_cells(lb: dict[str, Any]) -> None:
    cells = views.split_cells(lb)
    assert list(cells) == views.split_order(lb)
    assert cells["pointgroup"] == [d for d in views.datasets(lb) if d != "perovskites"]
    n = {r["split"]: r["n_datasets"] for r in lb["by_split"]}
    assert all(len(ds) == n[s] for s, ds in cells.items())


def test_retrain_gap(lb: dict[str, Any]) -> None:
    gap = views.retrain_gap(lb)
    assert [r["model"] for r in gap] == [
        m["name"] for m in sorted(lb["models"], key=lambda m: m["rank"])
    ]
    run = {(r["dataset"], r["split"], r["model"]): r for r in lb["results"]}
    for r in gap:
        a = run[r["dataset"], r["duplicate_of"], r["model"]]
        b = run[r["dataset"], r["split"], r["model"]]
        assert r["nmae"] == [a["test"]["nmae"], b["test"]["nmae"]]
        assert r["ratio"] == pytest.approx(max(r["nmae"]) / min(r["nmae"]))
        (alo, ahi), (blo, bhi) = a["test_ci"]["nmae"], b["test_ci"]["nmae"]
        assert r["separated"] is (ahi < blo or bhi < alo)
        assert r["halfwidth"] == pytest.approx((ahi - alo) / 2 / a["test"]["nmae"])
    # CR8: MEGNet +47 %, 5 of 7 models with disjoint CIs
    worst = max(gap, key=lambda r: r["ratio"])
    assert worst["model"] == "MEGNet" and round(worst["ratio"], 2) == 1.47
    assert sum(r["separated"] for r in gap) == 5
    assert views.retrain_gap({**lb, "duplicates": []}) == []


def test_nested_test_sets(lb: dict[str, Any]) -> None:
    nested = views.nested_test_sets(lb, ROOT / "data" / "splits")
    assert nested == [
        {"dataset": "jdft2d", "splits": ["pointgroup", "crystalsys"], "n_test": [153, 90]}
        | {"n_shared": 90},
        {"dataset": "log_kvrh", "splits": ["pointgroup", "crystalsys"], "n_test": [2085, 1698]}
        | {"n_shared": 1663},
    ]
    assert len(views.nested_test_sets(lb, ROOT / "data" / "splits", share=0.0)) > len(nested)


def test_headline_sensitivity(lb: dict[str, Any]) -> None:
    h = views.headline_sensitivity(lb)
    w = h["worst"]
    assert (w["dataset"], w["split"], w["model"]) == ("jdft2d", "elements", "MEGNet")  # CR10
    assert round(w["mean"], 3) == 0.457 and round(w["mean_without"], 3) == 0.378
    megnet = next(m for m in lb["models"] if m["name"] == "MEGNet")
    assert w["rank_without"] == megnet["rank"]
    by_name = {m["name"]: m for m in lb["models"]}
    assert [by_name[m]["rank_median"] for m in h["median_order"]] == list(
        range(1, len(lb["models"]) + 1)
    )
    assert h["median_order"][:3] == sorted(by_name, key=lambda m: by_name[m]["rank"])[:3]
    assert sorted(map(sorted, h["swaps"])) == [["AMMExpress", "CrabNet"], ["MEGNet", "SchNet"]]
    assert (h["n_worse_than_dummy"], h["n_worse_in_aggregates"]) == (11, 10)
    assert [round(x, 2) for x in h["dummy_nmae"]] == [0.80, 1.34]
