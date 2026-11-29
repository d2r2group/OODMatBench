"""Tables derived from `results/` for display: what the paper's figures plot and
the site export (`oodmatbench.sitedata`) writes, computed once here so both show the same numbers.

Display orders:

- models: `catalog.model_order` (catalog models in `catalog.MODELS` order, composition-only
  first, then submitted models by input type and name), restricted to the models in
  `leaderboard.json`, so a newly ingested or submitted model appears without code changes;
- datasets: `catalog.DATASETS` order (by size);
- splits: by **observed difficulty**: `random` first, then the OOD splits by increasing geometric
  mean over models of their `by_split` degradation (itself the geometric mean over the split's
  aggregate cells, so the duplicate perovskites `pointgroup` is left out); ties keep
  `catalog.SPLITS` order. The order is recomputed from the results, so it may change when models
  are added.

Tables (one function each; the figure that plots it in brackets):

- `cell_metric`, `cell_degradation`, `by_split`, `by_dataset`: per-cell and averaged metrics with
  their CIs (Figs 2, S3, S4);
- `rank_table`, `tau_table`: ranks per split and the headline, Kendall τ_b of each OOD ranking vs
  the random one (Fig. 4);
- `input_table`: composition-only vs structure models (Fig. 3);
- `val_test_runs`, `rank_agreement`: val (ID) vs test error per run and τ_b of the val vs test
  rankings per cell (Figs 5, S6);
- `diagnostics_table`: degradation of every aggregate cell with its model-free split diagnostics
  (Figs 6, S5);
- `overfit_runs`: train vs test error per run (Fig. S1); `matbench_table`: random split vs the
  published Matbench MAE (Fig. S2);
- `parity_extent`, `parity_bins`: hexbin parity plots (Fig. S7);
- `element_table`, `random_map`, `delta_map`, `held_out_elements`: per-element errors (Fig. S8);
- `held_out_groups`: the held-out groups of every OOD split (Table S2);
- caveats the site and paper state next to the CIs and the headline: `few_group_cells` (cells
  whose CI covers material sampling only), `split_cells` (the datasets each split averages over),
  `retrain_gap` (the duplicate split as a retraining check), `nested_test_sets` and
  `headline_sensitivity` (the worst cell, the median view, cells worse than the dummy).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oodmatbench.bootstrap import PT_GROUP
from oodmatbench.catalog import DATASETS, SPLITS, aggregate, is_ood, model_order
from oodmatbench.leaderboard import read_aggregates
from oodmatbench.permaterial import hex_centers
from oodmatbench.scoring import DEFAULT_OUT, MEDIAN_HEADLINE, TAU
from oodmatbench.splits import DEFAULT_OUT as DEFAULT_SPLITS

ALL_OOD = "all OOD"  # group label of the headline (every aggregate cell) next to the splits
DISTANCE_FEATURES = "magpie"  # features of the split distance (`split_distance.csv`)
DISTANCE = "test_val_ratio"
# Model-free split diagnostics of `diagnostics_table`: k-NN feature distance of the test set to
# train ÷ that of the val set, target shift (W1 ÷ MAD), train frequency of the rarest element.
DIAGNOSTICS = (DISTANCE, "target_w1_mad", "test_rarest_element_train_fraction")
ELEMENT_MIN_N = 10  # test materials an element needs in a test set to get an element error
# OOD cells with at most this many held-out groups: their group bootstrap is (nearly) a plain
# material bootstrap, so the CI says nothing about which group was held out.
FEW_GROUPS = 2
# Two test sets of one dataset count as nested when they share at least this share of the smaller.
NESTED_SHARE = 0.9


@dataclass
class Results:
    """Lazy view of a `results/` directory: `leaderboard` (parsed JSON), `aggregates`
    (`aggregate_bootstrap.csv`) and `csv(name)`."""

    root: Path = DEFAULT_OUT
    _leaderboard: dict[str, Any] | None = field(default=None, repr=False)
    _aggregates: pd.DataFrame | None = field(default=None, repr=False)
    _csv: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    @property
    def leaderboard(self) -> dict[str, Any]:
        if self._leaderboard is None:
            self._leaderboard = json.loads((self.root / "leaderboard.json").read_text())
        return self._leaderboard

    @property
    def aggregates(self) -> pd.DataFrame:
        """`aggregate_bootstrap.csv`, with empty `group` / `vs` as `""` (not NaN)."""
        if self._aggregates is None:
            self._aggregates = read_aggregates(self.root / "aggregate_bootstrap.csv")
        return self._aggregates

    def csv(self, name: str) -> pd.DataFrame:
        """`results/<name>.csv`, cached; empty cells read as NaN, except in `held_out_groups`
        (group labels are text: the composition `NaN`, sodium nitride, is not a missing value)."""
        if name not in self._csv:
            self._csv[name] = pd.read_csv(
                self.root / f"{name}.csv", keep_default_na=name != "held_out_groups"
            )
        return self._csv[name]


# --- display orders ---------------------------------------------------------------------------


def models(lb: dict[str, Any]) -> list[str]:
    """Models in `lb`, in `catalog.model_order`."""
    return model_order({m["name"]: m["input"] for m in lb["models"]})


def datasets(lb: dict[str, Any]) -> list[str]:
    """Datasets in `lb`, in `catalog.DATASETS` order."""
    present = {d["name"] for d in lb["datasets"]}
    return [d for d in DATASETS if d in present]


def split_difficulty(lb: dict[str, Any]) -> dict[str, float]:
    """Per OOD split, the geometric mean over models of its `by_split` degradation (itself a
    geometric mean over the split's aggregate cells, so the splits need not average over the same
    datasets: `split_cells` names them)."""
    logs: dict[str, list[float]] = {}
    for row in lb["by_split"]:
        if is_ood(row["split"]) and row["degradation"] is not None:
            logs.setdefault(row["split"], []).append(math.log(row["degradation"]))
    return {s: math.exp(sum(v) / len(v)) for s, v in logs.items()}


def split_order(lb: dict[str, Any]) -> list[str]:
    """Splits in `lb`: `random` first, then OOD splits from least to most degradation."""
    present = {s["name"] for s in lb["splits"]}
    difficulty = split_difficulty(lb)
    ood = [s for s in SPLITS if s in present and is_ood(s)]
    missing = [s for s in ood if s not in difficulty]
    if missing:
        raise ValueError(f"no by_split degradation for {missing}")
    head = ["random"] if "random" in present else []
    return head + sorted(ood, key=lambda s: (difficulty[s], SPLITS.index(s)))


def duplicates(lb: dict[str, Any]) -> dict[tuple[str, str], str]:
    """(dataset, split) -> the split whose test set it duplicates."""
    return {(d["dataset"], d["split"]): d["duplicate_of"] for d in lb["duplicates"]}


# --- metrics per cell, split and dataset ------------------------------------------------------


def cell_metric(lb: dict[str, Any], metric: str) -> pd.DataFrame:
    """Per-cell test `metric` from `lb["results"]`: columns dataset, split, model, value,
    duplicate_of."""
    return pd.DataFrame(
        [
            {
                "dataset": r["dataset"],
                "split": r["split"],
                "model": r["model"],
                "value": r["test"][metric],
                "duplicate_of": r["duplicate_of"],
            }
            for r in lb["results"]
        ]
    )


def cell_degradation(lb: dict[str, Any]) -> pd.DataFrame:
    """Per aggregate (dataset, split) cell (OOD, duplicates left out), the test degradation over
    models: columns dataset, split, value (geometric mean), lo, hi (min and max over models),
    n_models."""
    df = cell_metric(lb, "degradation")
    df = df[df["duplicate_of"].isna() & df["value"].notna()].copy()
    df["log"] = np.log(df["value"].astype(float))
    g = df.groupby(["dataset", "split"], sort=False)
    out = pd.DataFrame(
        {
            "value": np.exp(g["log"].mean()),
            "lo": g["value"].min(),
            "hi": g["value"].max(),
            "n_models": g.size(),
        }
    )
    return out.reset_index()


def train_sizes(results: Results) -> pd.Series:
    """Per dataset, n_train of its `random` split (`split_stats.csv`), in `datasets` order."""
    stats = results.csv("split_stats")
    rnd = stats[stats["split"] == "random"].set_index("dataset")["n_train"]
    return rnd.reindex(datasets(results.leaderboard)).astype(int)


def by_split(lb: dict[str, Any], metric: str) -> pd.DataFrame:
    """`by_split` `metric` with its 95 % CI: columns model, split, value, lo, hi (rows without the
    metric, e.g. `random` degradation, left out)."""
    return pd.DataFrame(
        [
            {
                "model": r["model"],
                "split": r["split"],
                "value": r[metric],
                "lo": r["ci"][metric][0],
                "hi": r["ci"][metric][1],
            }
            for r in lb["by_split"]
            if r[metric] is not None
        ]
    )


def by_dataset(lb: dict[str, Any], metric: str) -> pd.DataFrame:
    """`by_dataset` `metric` (a `models` summary, e.g. `degradation`) with its 95 % CI: columns
    model, dataset, value, lo, hi."""
    return pd.DataFrame(
        [
            {
                "model": r["model"],
                "dataset": r["dataset"],
                "value": r[metric],
                "lo": r["ci"][metric][0],
                "hi": r["ci"][metric][1],
            }
            for r in lb["by_dataset"]
            if r[metric] is not None
        ]
    )


# --- ranks (Fig. 4) and input groups (Fig. 3) -------------------------------------------------


def rank_table(lb: dict[str, Any]) -> pd.DataFrame:
    """Ranks (1 = lowest normalized test MAE) per model and group (split, or `ALL_OOD` for the
    headline): columns model, group, rank, lo, hi (rank interval), p_rank. Ranks are within a
    pool, as in `leaderboard.json`: external-data models are ranked among themselves."""
    rows = [
        {"model": r["model"], "group": r["split"], "rank": r["rank"]}
        | {"lo": r["rank_ci"][0], "hi": r["rank_ci"][1], "p_rank": r["p_rank"]}
        for r in lb["by_split"]
    ] + [
        {"model": m["name"], "group": ALL_OOD, "rank": m["rank"]}
        | {"lo": m["rank_ci"][0], "hi": m["rank_ci"][1], "p_rank": m["p_rank"]}
        for m in lb["models"]
    ]
    return pd.DataFrame(rows)


def tau_table(results: Results) -> pd.DataFrame:
    """Kendall τ_b of each OOD ranking vs the random one (`tau` rows of
    `aggregate_bootstrap.csv`), indexed by group (OOD split or `ALL_OOD`): columns estimate, lo,
    hi, p."""
    agg = results.aggregates
    df = agg[(agg["scope"] == "tau") & (agg["metric"] == TAU)].copy()
    df["group"] = df["group"].replace("", ALL_OOD)
    return df.set_index("group")[["estimate", "lo", "hi", "p"]]


def input_table(results: Results) -> pd.DataFrame:
    """`input` rows of `aggregate_bootstrap.csv`: columns group (split, or `ALL_OOD`), model
    (input type, or `composition/structure` for the ratio), metric, estimate, lo, hi, p."""
    agg = results.aggregates
    df = agg[agg["scope"] == "input"].copy()
    df["group"] = df["group"].replace("", ALL_OOD)
    df.loc[df["vs"] != "", "model"] = df["model"] + "/" + df["vs"]
    return df[["group", "model", "metric", "estimate", "lo", "hi", "p"]].reset_index(drop=True)


# --- caveats of the CIs and the headline -------------------------------------------------------


def few_group_cells(results: Results) -> list[dict[str, Any]]:
    """OOD cells (duplicates included) with at most `FEW_GROUPS` held-out groups, in
    `split_stats.csv` order: dataset, split, n_groups."""
    stats = results.csv("split_stats")
    few = stats[stats["split"].map(is_ood) & (stats["n_held_out_groups"] <= FEW_GROUPS)]
    return [
        {"dataset": r["dataset"], "split": r["split"], "n_groups": int(r["n_held_out_groups"])}
        for r in few.to_dict("records")
    ]


def split_cells(lb: dict[str, Any]) -> dict[str, list[str]]:
    """Per split, the datasets its averages run over (aggregate cells; every dataset for
    `random`), in dataset order."""
    return {
        s: [d for d in datasets(lb) if s == "random" or aggregate(d, s)] for s in split_order(lb)
    }


def retrain_gap(lb: dict[str, Any]) -> list[dict[str, Any]]:
    """Per duplicate split and model (headline order): the test nMAE (with CI) on the original
    split and on its duplicate, which share the test set and the train + val pool and differ only
    in the random validation draw, so their gap is retraining noise. `ratio` = larger ÷ smaller,
    `separated` = the two CIs do not overlap, `halfwidth` = half the original's CI width ÷ its
    nMAE."""
    run = {(r["dataset"], r["split"], r["model"]): r for r in lb["results"]}
    ranked = sorted(lb["models"], key=lambda m: (m["rank"], models(lb).index(m["name"])))
    out = []
    for d in lb["duplicates"]:
        for m in ranked:
            a = run[d["dataset"], d["duplicate_of"], m["name"]]
            b = run[d["dataset"], d["split"], m["name"]]
            x, y = a["test"]["nmae"], b["test"]["nmae"]
            (alo, ahi), (blo, bhi) = a["test_ci"]["nmae"], b["test_ci"]["nmae"]
            out.append(
                {"dataset": d["dataset"], "split": d["split"], "duplicate_of": d["duplicate_of"]}
                | {"model": m["name"], "nmae": [x, y], "ci": [[alo, ahi], [blo, bhi]]}
                | {"ratio": max(x, y) / min(x, y), "separated": bool(ahi < blo or bhi < alo)}
                | {"halfwidth": (ahi - alo) / 2 / x}
            )
    return out


def nested_test_sets(
    lb: dict[str, Any], splits_dir: Path = DEFAULT_SPLITS, share: float = NESTED_SHARE
) -> list[dict[str, Any]]:
    """Pairs of aggregate cells of one dataset whose test sets share at least `share` of the
    smaller one (`data/splits/<dataset>/<split>/test_ids.txt`): dataset, splits [a, b], n_test
    [a, b] and n_shared. The aggregate CIs resample cells independently, so such pairs make them
    somewhat too narrow."""
    out = []
    ood = [s for s in split_order(lb) if is_ood(s)]
    for d in datasets(lb):
        cells = [s for s in ood if aggregate(d, s)]
        ids = {s: set((splits_dir / d / s / "test_ids.txt").read_text().split()) for s in cells}
        for i, a in enumerate(cells):
            for b in cells[i + 1 :]:
                shared = len(ids[a] & ids[b])
                if shared >= share * min(len(ids[a]), len(ids[b])):
                    out.append(
                        {"dataset": d, "splits": [a, b], "n_test": [len(ids[a]), len(ids[b])]}
                        | {"n_shared": shared}
                    )
    return out


def headline_sensitivity(lb: dict[str, Any]) -> dict[str, Any]:
    """How much single cells move the headline mean:

    - `worst`: the aggregate cell with the highest test nMAE (dataset, split, model, nmae, r2),
      its model's headline with and without it (`mean`, `mean_without`) and the model's rank
      by the headline without it (`rank_without`, within the same pool);
    - `median_order`: models by `ood_nmae_median` (the robustness view), `swaps`: the model pairs
      whose order differs between the headline and the median ranking;
    - `n_worse_than_dummy`: test cells with a MAE above the train-mean dummy,
      `n_worse_in_aggregates` those among the aggregate cells; `dummy_nmae`: [min, max] over test
      cells of the dummy's nMAE (≈ 1, off by the target shift between train and test).
    """
    mad = {d["name"]: d["mad"] for d in lb["datasets"]}
    cells = [r for r in lb["results"] if aggregate(r["dataset"], r["split"])]
    worst = max(cells, key=lambda r: r["test"]["nmae"])
    by_name = {m["name"]: m for m in lb["models"]}
    wm = by_name[worst["model"]]
    without = (wm["ood_nmae"] * wm["n_ood"] - worst["test"]["nmae"]) / (wm["n_ood"] - 1)
    pool = [m for m in lb["models"] if m["external_data"] == wm["external_data"]]
    rank_without = 1 + sum(m["ood_nmae"] < without for m in pool if m["name"] != wm["name"])
    order = models(lb)
    headline = sorted(order, key=lambda m: (by_name[m]["ood_nmae"], order.index(m)))
    median = sorted(order, key=lambda m: (by_name[m][MEDIAN_HEADLINE], order.index(m)))
    swaps = [
        [a, b]
        for i, a in enumerate(headline)
        for b in headline[i + 1 :]
        if median.index(a) > median.index(b)
    ]
    dummy = [r["test"]["dummy_mae"] / mad[r["dataset"]] for r in lb["results"]]
    return {
        "worst": {k: worst[k] for k in ("dataset", "split", "model")}
        | {"nmae": worst["test"]["nmae"], "r2": worst["test"]["r2"]}
        | {"mean": wm["ood_nmae"], "mean_without": without, "rank_without": rank_without},
        "median_order": median,
        "swaps": swaps,
        "n_worse_than_dummy": sum(r["worse_than_dummy"] for r in lb["results"]),
        "n_worse_in_aggregates": sum(r["worse_than_dummy"] for r in cells),
        "dummy_nmae": [min(dummy), max(dummy)],
    }


# --- val vs test (Figs 5, S6) and train vs test (Fig. S1) -------------------------------------


def _test_nmae(lb: dict[str, Any]) -> pd.DataFrame:
    """Every run outside the duplicate splits: columns dataset, split, model, val, test (nMAE)."""
    return pd.DataFrame(
        [
            {
                "dataset": r["dataset"],
                "split": r["split"],
                "model": r["model"],
                "val": r["val"]["nmae"],
                "test": r["test"]["nmae"],
            }
            for r in lb["results"]
            if r["duplicate_of"] is None
        ]
    )


def val_test_runs(lb: dict[str, Any]) -> pd.DataFrame:
    """Every run outside the duplicate splits: columns dataset, split, model, val, test (nMAE),
    ratio (test / val)."""
    df = _test_nmae(lb)
    df["ratio"] = df["test"] / df["val"]
    return df


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall τ_b of two equal-length vectors (NaN if either has no untied pair)."""
    i, j = np.triu_indices(len(x), k=1)
    dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    untied = np.sqrt(np.count_nonzero(dx) * np.count_nonzero(dy))
    return float((dx * dy).sum() / untied) if untied > 0 else float("nan")


def rank_agreement(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, split) of `runs` (`val_test_runs`) with ≥ 3 models, Kendall τ_b between val
    and test nMAE: columns dataset, split, tau."""
    rows = [
        {
            "dataset": d,
            "split": s,
            "tau": kendall_tau(g["val"].to_numpy(), g["test"].to_numpy()),
        }
        for (d, s), g in runs.groupby(["dataset", "split"], sort=False)
        if len(g) >= 3
    ]
    return pd.DataFrame(rows, columns=["dataset", "split", "tau"])


def overfit_runs(results: Results) -> pd.DataFrame:
    """Every run with train metrics (`metrics_train.csv`) outside the duplicate splits: columns
    dataset, split, model, test (nMAE), source (`recomputed` / `reported`), train (nMAE), ratio
    (test / train)."""
    test = _test_nmae(results.leaderboard).drop(columns="val")
    train = results.csv("metrics_train")[["dataset", "split", "model", "source", "nmae"]]
    df = test.merge(train.rename(columns={"nmae": "train"}), on=["dataset", "split", "model"])
    df["ratio"] = df["test"] / df["train"]
    return df


def matbench_table(results: Results) -> pd.DataFrame:
    """`matbench_comparison.csv` restricted to the leaderboard's models and datasets, in display
    order (dataset, then model)."""
    lb = results.leaderboard
    model_order, dataset_order = models(lb), datasets(lb)
    df = results.csv("matbench_comparison")
    df = df[df["model"].isin(model_order) & df["dataset"].isin(dataset_order)].copy()
    df["_d"] = df["dataset"].map(dataset_order.index)
    df["_m"] = df["model"].map(model_order.index)
    return df.sort_values(["_d", "_m"]).drop(columns=["_d", "_m"]).reset_index(drop=True)


# --- split diagnostics (Figs 6, S5) and held-out groups (Table S2) ----------------------------


def diagnostics_table(results: Results) -> pd.DataFrame:
    """Aggregate cells with their degradation (`cell_degradation`: value, lo, hi, n_models) and
    the `DIAGNOSTICS` columns (`split_distance.csv` for `DISTANCE_FEATURES`, `split_stats.csv`)."""
    cells = cell_degradation(results.leaderboard)
    dist = results.csv("split_distance")
    dist = dist[dist["features"] == DISTANCE_FEATURES][["dataset", "split", DISTANCE]]
    stats = results.csv("split_stats")[["dataset", "split", *DIAGNOSTICS[1:]]]
    return cells.merge(dist, on=["dataset", "split"], how="left").merge(
        stats, on=["dataset", "split"], how="left"
    )


def spearman(x: pd.Series, y: pd.Series) -> float:
    """Spearman rho (average ranks for ties) over the rows where both are finite."""
    ok = np.isfinite(x.to_numpy(dtype=float)) & np.isfinite(y.to_numpy(dtype=float))
    rx, ry = x[ok].rank(), y[ok].rank()
    return float(np.corrcoef(rx, ry)[0, 1])


def group_label(group: str, split: str) -> str:
    """Display name of a held-out group: `group18` -> `group 18` on `ptgroups`."""
    return f"group {group.removeprefix('group')}" if split == "ptgroups" else group


def held_out_groups(results: Results) -> pd.DataFrame:
    """Per OOD (dataset, split) in display order: columns dataset, split, n_groups, n_test (of
    the split, `split_stats.csv`: a material can be in several `elements` / `ptgroups` groups, so
    the groups' `n_test` can add up to more) and groups, a list of (`group_label`, n_test),
    largest first."""
    lb = results.leaderboard
    held = results.csv("held_out_groups")
    n_test = results.csv("split_stats").set_index(["dataset", "split"])["n_test"]
    rows = []
    for (d, s), g in held.groupby(["dataset", "split"], sort=False):
        d, s = str(d), str(s)
        g = g.sort_values(["n_test", "group"], ascending=[False, True], kind="stable")
        rows.append(
            {
                "dataset": d,
                "split": s,
                "n_groups": len(g),
                "n_test": int(n_test[(d, s)]),
                "groups": [
                    (group_label(x, s), int(n))
                    for x, n in zip(g["group"], g["n_test"], strict=True)
                ],
            }
        )
    df = pd.DataFrame(rows, columns=["dataset", "split", "n_groups", "n_test", "groups"])
    order = {"dataset": datasets(lb), "split": [s for s in split_order(lb) if is_ood(s)]}
    df = df[df["dataset"].isin(order["dataset"]) & df["split"].isin(order["split"])]
    df = df.sort_values(list(order), key=lambda col: col.map(order[str(col.name)].index))
    return df.reset_index(drop=True)


# --- per-material views: parity (Fig. S7) and element errors (Fig. S8) ------------------------


def best_model(lb: dict[str, Any]) -> str:
    """The headline rank-1 model (first in `models` order on ties)."""
    ranks = {m["name"]: m["rank"] for m in lb["models"]}
    return min(models(lb), key=lambda m: ranks[m])


def parity_extent(results: Results, dataset: str, split: str, model: str) -> pd.Series:
    """The `parity_extent.csv` row of one panel (lo, hi, gridsize, n_test, n_outside)."""
    ext = results.csv("parity_extent")
    row = ext[(ext["dataset"] == dataset) & (ext["split"] == split) & (ext["model"] == model)]
    if len(row) != 1:
        raise ValueError(f"no parity extent for {dataset} {split} {model}")
    return row.iloc[0]


def parity_bins(results: Results, dataset: str, split: str, model: str) -> pd.DataFrame:
    """Hexbins of one parity panel with their centers (`permaterial.hex_centers`): columns x, y,
    count."""
    hb = results.csv("parity_hexbin")
    rows = hb[(hb["dataset"] == dataset) & (hb["split"] == split) & (hb["model"] == model)]
    ext = parity_extent(results, dataset, split, model)
    x, y = hex_centers(rows["col"], rows["row"], ext["lo"], ext["hi"], int(ext["gridsize"]))
    return pd.DataFrame({"x": x, "y": y, "count": rows["count"].to_numpy()})


def element_table(results: Results, dataset: str) -> pd.DataFrame:
    """`element_errors.csv` rows of `dataset` and the models in `leaderboard.json`."""
    df = results.csv("element_errors")
    return df[(df["dataset"] == dataset) & df["model"].isin(models(results.leaderboard))]


def random_map(table: pd.DataFrame, min_n: int = ELEMENT_MIN_N) -> pd.Series:
    """Per element with ≥ `min_n` random test materials, the mean over the models of `table`
    (`element_table`) of its nMAE."""
    rnd = table[(table["split"] == "random") & (table["n_test"] >= min_n)]
    return rnd.groupby("element")["nmae"].mean()


def delta_map(table: pd.DataFrame, split: str, min_n: int = ELEMENT_MIN_N) -> pd.Series:
    """Per element with ≥ `min_n` test materials in both `split` and `random`: log2 of the
    geometric mean over the models of `table` of MAE(split) / MAE(random)."""
    key = ["model", "element"]
    rnd = table[(table["split"] == "random") & (table["n_test"] >= min_n)].set_index(key)["mae"]
    ood = table[(table["split"] == split) & (table["n_test"] >= min_n)].set_index(key)["mae"]
    both = pd.concat({"ood": ood, "rnd": rnd}, axis=1, join="inner")
    ratio = both["ood"] / both["rnd"]
    logs = pd.Series(np.log2(ratio.to_numpy(dtype=float)), index=ratio.index)
    return logs.groupby(level="element").mean()


def held_out_elements(results: Results, dataset: str, split: str) -> set[str]:
    """Elements held out by `split` (`elements`: the held-out elements; `ptgroups`: every element
    of a held-out group); empty for other splits."""
    groups = results.csv("held_out_groups")
    labels = set(groups[(groups["dataset"] == dataset) & (groups["split"] == split)]["group"])
    if split == "elements":
        return labels
    if split == "ptgroups":
        return {e for e, g in PT_GROUP.items() if f"group{g}" in labels}
    return set()
