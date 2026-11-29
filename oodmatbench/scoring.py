"""Score every model on the canonical val/test IDs: `results/metrics.csv`,
`results/bootstrap.csv` and `results/aggregate_bootstrap.csv`.

Models are the folders of `models/` that have a `metadata.yml`, in display order
(`catalog.model_order`: catalog models first, then submitted ones), so a model joins by being
ingested or submitted; none is required. Per (dataset, split) and scored set (val, test):

- every model is scored on all canonical IDs of the set (`data/splits/`, ID file order; targets
  from `data/targets/`). An ID the model does not predict gets the split's mean training target
  (`predictions.fill_missing`, at most `predictions.MAX_FALLBACK` and `MAX_FALLBACK_N` of a
  set). So far only CrabNet
  misses IDs (the single-element materials it drops);
- `metrics.csv` has one row per (dataset, split, set, model): `n_canonical`, `n_predicted` (the
  model's own predictions), `n_fallback` = n_canonical - n_predicted, `coverage` = n_predicted /
  n_canonical, and `metrics.score` on the canonical IDs (MAE, RMSE, R², normalized MAE with
  `results/dataset_mad.csv`, the train-mean dummy's MAE), plus for OOD test rows the degradation
  ratio to the same model's `random` test MAE. `source` is `recomputed` (from the predictions) on
  every row: every ingested model has predictions for the whole grid;
- `bootstrap.csv` has the 95 % test-sampling CIs (`oodmatbench.bootstrap`, resampled on the
  canonical test IDs, so all models share the resamples) of each test row's metrics and
  degradation ratio: `dataset, split, model, metric, estimate, lo, hi`;
- `aggregate_bootstrap.csv` has the 95 % CIs of the leaderboard aggregates (`aggregate_rows`): a
  mean over (dataset, split) cells, `catalog.aggregate` ones for OOD means, is resampled by taking
  the same mean over the cells' resample k (`AGGREGATION`: geometric for the degradation ratio,
  median for R², which is unbounded below, arithmetic otherwise), plus per model the median of the
  headline cells (`MEDIAN_HEADLINE`, a robustness view of the headline mean). Cells have
  independent resamples (except that a dataset's degradation ratios share its `random` resamples)
  and the models of a cell share them, so differences between models and ranks are paired. Ranks
  are taken within a pool: models using external training data (`metadata.yml` `training_data`)
  are ranked apart from the others. Scope
  `input` pools the models by input type (`metadata.yml` `input`, Fig. 3), scope `tau` compares
  the random-split ranking with each OOD ranking (Kendall τ_b, Fig. 4). Columns
  `scope, group, model, vs, metric, estimate, lo, hi, p`.

The archives' own metrics files were already reproduced from the predictions at ingestion
(`models/<model>/runs.csv`, `metrics_max_diff`). Files are written only if their content changed
(`repr` floats, empty cell = not applicable).

Usage: `python -m oodmatbench.scoring [--models DIR] [--splits DIR] [--targets DIR]
[--mad FILE] [--out DIR]` (defaults `models`, `data/splits`, `data/targets`,
`results/dataset_mad.csv`, `results`)
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import statistics
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from oodmatbench import bootstrap, catalog, metadata, metrics, predictions, targets
from oodmatbench.catalog import DATASETS, SPLITS
from oodmatbench.splits import DEFAULT_OUT as DEFAULT_SPLITS

DEFAULT_MODELS = Path("models")
DEFAULT_OUT = Path("results")
SCORED_SETS = ("val", "test")
SCORE_METRICS = ("mae", "rmse", "r2", "nmae", "dummy_mae")
METRICS_COLUMNS = (
    "dataset",
    "split",
    "set",
    "model",
    "source",
    "n_canonical",
    "n_predicted",
    "n_fallback",
    "coverage",
    *SCORE_METRICS,
    "degradation",
)
BOOTSTRAP_METRICS = ("mae", "rmse", "r2", "nmae", "degradation")
BOOTSTRAP_COLUMNS = ("dataset", "split", "model", "metric", "estimate", "lo", "hi")
AGGREGATE_COLUMNS = ("scope", "group", "model", "vs", "metric", "estimate", "lo", "hi", "p")
# Aggregate -> (cells, cell metric): `ood` = the aggregate cells, `random` = the random split.
SUMMARIES = {
    "ood_nmae": ("ood", "nmae"),
    "random_nmae": ("random", "nmae"),
    "degradation": ("ood", "degradation"),
    "ood_r2": ("ood", "r2"),
}
SPLIT_METRICS = ("nmae", "r2", "degradation")
INPUT_METRICS = ("degradation", "r2")
# How a cell metric is averaged over cells (arithmetic mean if absent): ratios geometrically (2 and
# 1/2 cancel); R² by the median, since one cell far below 0 (jdft2d) would dominate a mean.
AGGREGATION = {"degradation": "geometric", "r2": "median"}
# Robustness view of the headline: the median of its cells' nMAE (model scope only). The headline
# stays the mean, which a single blown-up cell can move; the median shows how much.
MEDIAN_HEADLINE = "ood_nmae_median"
INPUT_RATIO = "degradation_ratio"
HEADLINE = "ood_nmae"
TAU = "kendall_tau"
Row = Mapping[str, object]
Cell = tuple[str, str, str]  # (dataset, split, model)


def discover_models(models_dir: Path = DEFAULT_MODELS) -> list[str]:
    """Models: folders of `models_dir` with a valid `metadata.yml`, in `catalog.model_order`.

    `ValueError` if a metadata file is invalid or no model is found.
    """
    found = sorted(p.parent.name for p in models_dir.glob("*/metadata.yml"))
    if not found:
        raise ValueError(f"{models_dir}: no model with a metadata.yml")
    return catalog.model_order({m: metadata.load(models_dir, m)["input"] for m in found})


def external(models_dir: Path, models: Sequence[str]) -> dict[str, bool]:
    """Model -> whether it uses external training data (`metadata.yml` `training_data`)."""
    return {m: bool(metadata.load(models_dir, m)["training_data"]["external_data"]) for m in models}


@dataclass
class SplitData:
    """One (dataset, split): canonical IDs per set, every model's own predictions per set and the
    mean training target (the fallback for IDs a model does not predict)."""

    ids: dict[str, list[str]]  # set -> canonical IDs (ID file order)
    preds: dict[str, dict[str, pd.Series]]  # model -> set -> y_pred indexed by mat_id
    train_mean: float

    def filled(self, model: str, s: str) -> pd.Series:
        """`model`'s predictions of every canonical ID of set `s` (ID file order), missing ones
        set to `train_mean` (`predictions.fill_missing`; `load_split` checked the limit)."""
        return predictions.fill_missing(
            self.preds[model][s], self.ids[s], self.train_mean, where=f"{model} {s}"
        )


def load_split(
    dataset: str,
    split: str,
    models: Sequence[str],
    y_true: pd.Series,
    *,
    models_dir: Path = DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
    roots: Mapping[str, Path] | None = None,
) -> SplitData:
    """Canonical IDs and predictions of (dataset, split), `y_true` the dataset's targets by
    `mat_id`; `roots` maps a model to the folder holding its directory if not `models_dir`.
    `ValueError` if a model predicts a material outside the canonical set or leaves more than
    `predictions.MAX_FALLBACK` of a scored set to the fallback."""
    folder = splits_dir / dataset / split
    ids = {s: (folder / f"{s}_ids.txt").read_text().splitlines() for s in ("train", *SCORED_SETS)}
    preds: dict[str, dict[str, pd.Series]] = {}
    for model in models:
        root = (roots or {}).get(model, models_dir)
        df = predictions.read(predictions.prediction_path(root, model, dataset, split))
        preds[model] = {}
        for s in SCORED_SETS:
            got = df[df["set"] == s].set_index("mat_id")["y_pred"]
            stray = set(got.index) - set(ids[s])
            if stray:
                raise ValueError(
                    f"{model} {dataset}/{split} {s}: not canonical {s} IDs: {sorted(stray)[:5]}"
                )
            preds[model][s] = got
    train_mean = float(y_true.loc[ids["train"]].mean())
    for model, sets in preds.items():
        for s, got in sets.items():
            predictions.fill_missing(
                got, ids[s], train_mean, where=f"{model} {dataset}/{split} {s}"
            )
    return SplitData(ids, preds, train_mean)


def _num(value: object) -> str:
    """CSV cell: `repr` of a float, `str` of anything else, empty for None/NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return repr(value) if isinstance(value, float) else str(value)


def csv_bytes(columns: Sequence[str], rows: Iterable[Row]) -> bytes:
    """CSV text of `rows` (dicts) under `columns`; cells as in `_num`."""
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(columns)
    for row in rows:
        w.writerow(_num(row.get(c)) for c in columns)
    return text.getvalue().encode()


def close(a: object, b: object, rel_tol: float = 1e-9, abs_tol: float = 1e-12) -> bool:
    """`a == b`, but numbers (also numeric strings, as in CSV cells) only up to the tolerances,
    recursing into mappings and sequences: scores differ in the last bits between CPU
    architectures (e.g. arm64 and x86-64 numpy), so committed results are compared with this."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(close(a[k], b[k], rel_tol, abs_tol) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(
            close(x, y, rel_tol, abs_tol) for x, y in zip(a, b, strict=True)
        )
    if a == b:
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        x, y = float(a), float(b)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol)


def score_all(
    models: Sequence[str],
    *,
    models_dir: Path = DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    mad: Mapping[str, float],
    datasets: Iterable[str] = tuple(DATASETS),
    n_resamples: int = bootstrap.N_RESAMPLES,
    roots: Mapping[str, Path] | None = None,
) -> tuple[list[Row], list[Row], dict[Cell, dict[str, np.ndarray]]]:
    """`(metrics rows, bootstrap rows, cell samples)` over every dataset and split.

    The third item maps (dataset, split, model) to the test-set resamples of `SPLIT_METRICS` (no
    degradation on `random`).
    `roots` maps a model to the folder holding its directory if not `models_dir` (a submission
    scored next to `models/`).
    """
    metric_rows: list[Row] = []
    boot_rows: list[Row] = []
    samples: dict[Cell, dict[str, np.ndarray]] = {}
    for dataset in datasets:
        y = targets.read_targets(targets.target_path(targets_dir, dataset)).set_index("mat_id")
        y_true = y["y_true"]
        random_mae: dict[str, float] = {}
        random_samples: dict[str, np.ndarray] = {}
        for split in SPLITS:
            data = load_split(
                dataset,
                split,
                models,
                y_true,
                models_dir=models_dir,
                splits_dir=splits_dir,
                roots=roots,
            )
            y_train = y_true.loc[data.ids["train"]].to_numpy()
            for s in SCORED_SETS:
                t = y_true.loc[data.ids[s]].to_numpy()
                for model in models:
                    own = data.preds[model][s]
                    row: dict[str, object] = {
                        "dataset": dataset,
                        "split": split,
                        "set": s,
                        "model": model,
                        "source": "recomputed",
                        "n_canonical": len(data.ids[s]),
                        "n_predicted": len(own),
                        "n_fallback": len(data.ids[s]) - len(own),
                        "coverage": len(own) / len(data.ids[s]),
                    }
                    sc = metrics.score(
                        t,
                        data.filled(model, s).to_numpy(),
                        y_train=y_train,
                        mad_value=mad[dataset],
                    )
                    row |= sc
                    if s == "test":
                        if split == "random":
                            random_mae[model] = sc["mae"]
                        else:
                            row["degradation"] = metrics.degradation_ratio(
                                sc["mae"], random_mae[model]
                            )
                    metric_rows.append(row)
            boot_rows += _bootstrap_rows(
                dataset,
                split,
                data,
                y_true,
                y_train,
                mad[dataset],
                metric_rows,
                random_samples,
                samples,
                splits_dir=splits_dir,
                targets_dir=targets_dir,
                n_resamples=n_resamples,
            )
    return metric_rows, boot_rows, samples


def _bootstrap_rows(
    dataset: str,
    split: str,
    data: SplitData,
    y_true: pd.Series,
    y_train: np.ndarray,
    mad_value: float,
    metric_rows: Sequence[Row],
    random_samples: dict[str, np.ndarray],
    cell_samples: dict[Cell, dict[str, np.ndarray]],
    *,
    splits_dir: Path,
    targets_dir: Path,
    n_resamples: int,
) -> list[Row]:
    """CI rows of the test set of (dataset, split); fills `random_samples` on `random` and
    `cell_samples` with every model's resamples of `SPLIT_METRICS`."""
    ids, weights = bootstrap.split_weights(
        dataset,
        split,
        splits_dir=splits_dir,
        targets_dir=targets_dir,
        n_resamples=n_resamples,
    )
    estimates = {
        r["model"]: r
        for r in metric_rows
        if (r["dataset"], r["split"], r["set"]) == (dataset, split, "test")
    }
    t = y_true.loc[ids].to_numpy()
    w = weights.astype(float)
    rows: list[Row] = []
    for model in data.preds:
        samples = bootstrap.bootstrap_score(
            t,
            data.filled(model, "test").loc[ids].to_numpy(),
            w,
            y_train=y_train,
            mad_value=mad_value,
        )
        if split == "random":
            random_samples[model] = samples["mae"]
        else:
            samples["degradation"] = bootstrap.degradation_samples(
                samples["mae"], random_samples[model]
            )
        cell_samples[dataset, split, model] = {m: samples[m] for m in SPLIT_METRICS if m in samples}
        for metric in BOOTSTRAP_METRICS:
            if metric not in samples:
                continue
            lo, hi = bootstrap.ci(samples[metric])
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "model": model,
                    "metric": metric,
                    "estimate": estimates[model][metric],
                    "lo": lo,
                    "hi": hi,
                }
            )
    return rows


def average(values: Sequence[float], metric: str, how: str | None = None) -> float:
    """`AGGREGATION` average of `metric` point estimates, as the leaderboard takes it (`how`
    overrides it: "arithmetic", "geometric" or "median")."""
    how = how or AGGREGATION.get(metric, "arithmetic")
    if how == "geometric":
        return math.exp(math.fsum(map(math.log, values)) / len(values))
    if how == "median":
        return statistics.median(values)
    return math.fsum(values) / len(values)


def _average_samples(stack: np.ndarray, metric: str, how: str | None = None) -> np.ndarray:
    """Per-resample `average` of `metric` over the cells (rows) of `stack`."""
    how = how or AGGREGATION.get(metric, "arithmetic")
    if how == "geometric":
        return np.exp(np.log(stack).mean(axis=0))
    if how == "median":
        return np.asarray(np.median(stack, axis=0))
    return stack.mean(axis=0)


def _ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks along axis 0 (lowest first; ties share the lower rank)."""
    return 1 + (values[None, :] < values[:, None]).sum(axis=1)


def _kendall_tau(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Kendall τ_b between `x` and `y` along axis 0 (models), for each column (resample); NaN
    where either has no untied pair."""
    i, j = np.triu_indices(len(x), k=1)
    dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    untied = np.sqrt(np.count_nonzero(dx, axis=0) * np.count_nonzero(dy, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(untied > 0, (dx * dy).sum(axis=0) / untied, np.nan)


def _rank_ci(ranks: np.ndarray, level: float = bootstrap.LEVEL) -> tuple[int, int]:
    """Percentile interval of integer resample ranks (an observed rank at each end)."""
    alpha = (1 - level) / 2
    lo, hi = np.quantile(ranks, [alpha, 1 - alpha], method="inverted_cdf")
    return int(lo), int(hi)


def aggregate_rows(
    estimates: Mapping[Cell, Mapping[str, object]],
    samples: Mapping[Cell, Mapping[str, np.ndarray]],
    models: Sequence[str],
    inputs: Mapping[str, str] | None = None,
    pools: Mapping[str, bool] | None = None,
) -> list[Row]:
    """Rows of `aggregate_bootstrap.csv`: CIs of the leaderboard aggregates.

    `estimates` and `samples` map (dataset, split, model) to its test-set point estimates and
    resamples (as `score_all` returns them). Each aggregate's resample k is the same average
    (`average`, per `AGGREGATION`) over its cells' resample k. `scope` and `group`:

    - `model` (group empty): `SUMMARIES` per model, and `MEDIAN_HEADLINE` (median over the
      headline's cells);
    - `split` (group = split): `SPLIT_METRICS` per model over the datasets (aggregate cells; every
      dataset for `random`, which has no degradation);
    - `dataset` (group = dataset): `SUMMARIES` per model over the dataset's cells;
    - `difference` (group empty, metric `ood_nmae`): headline of `model` minus that of `vs` for each
      pair in `models` order, paired; `p` = fraction of resamples with model >= vs;
    - `rank` (group empty with metric `ood_nmae`, or a split with metric `nmae`): `estimate` = the
      point rank among the models of the same pool (`pools`: model -> uses external data; one
      pool if None; 1 = lowest, ties share the lower rank), [lo, hi] its percentile interval over
      the resamples and `p` the fraction of resamples with that same rank;
    - `input` (group = OOD split, or empty for all aggregate cells; model = input type, from
      `inputs`, model -> `composition` / `structure`): `INPUT_METRICS` over the cells of every
      model of that type (pooled: the geometric mean for degradation equals the geometric mean of
      the models' own means; the R² median is over all pooled cells). With both types present, a
      row with model `composition`, vs `structure`, metric `degradation_ratio` = composition /
      structure degradation, paired; `p` = fraction of resamples with ratio >= 1;
    - `tau` (vs `random`, model empty, metric `kendall_tau`; group = OOD split, comparing its `nmae`
      ranking, or empty, comparing the headline ranking): Kendall τ_b between the models' `random`
      `nmae` and the group's ranking metric, on the point estimates and per resample (paired; the
      random and OOD cells have independent resamples); `p` = fraction of resamples with τ <= 0.
      Needs at least 3 models.

    Rows with no cells (e.g. a dataset subset without OOD splits) are left out.
    """
    datasets = list(dict.fromkeys(d for d, _, _ in estimates))
    splits = list(dict.fromkeys(s for _, s, _ in estimates))

    def cells(
        model: str, kind: str, dataset: str | None = None, split: str | None = None
    ) -> list[Cell]:
        return [
            (d, s, model)
            for d in datasets
            for s in splits
            if (d, s, model) in estimates
            and (dataset is None or d == dataset)
            and (split is None or s == split)
            and (catalog.aggregate(d, s) if kind == "ood" else s == "random")
        ]

    def summarize(
        keys: list[Cell], metric: str, how: str | None = None
    ) -> tuple[float, np.ndarray]:
        values = [float(estimates[k][metric]) for k in keys]  # type: ignore[arg-type]
        stack = np.stack([samples[k][metric] for k in keys])
        return average(values, metric, how), _average_samples(stack, metric, how)

    rows: list[Row] = []
    # Resamples of the rankings: (aggregate group, metric) -> per model (estimate, samples).
    ranked: dict[tuple[str, str], dict[str, tuple[float, np.ndarray]]] = {}

    def add(scope: str, group: str, model: str, metric: str, est: float, s: np.ndarray) -> None:
        lo, hi = bootstrap.ci(s)
        rows.append(
            {"scope": scope, "group": group, "model": model, "metric": metric}
            | {"estimate": est, "lo": lo, "hi": hi}
        )

    for scope, groups in (("model", [""]), ("split", splits), ("dataset", datasets)):
        for model in models:
            for group in groups:
                specs: list[tuple[str, str, str, str | None]]
                if scope == "split":
                    kind = "random" if group == "random" else "ood"
                    specs = [
                        (m, kind, m, None)
                        for m in SPLIT_METRICS
                        if kind == "ood" or m != "degradation"
                    ]
                else:
                    specs = [(name, *SUMMARIES[name], None) for name in SUMMARIES]
                    if scope == "model":
                        specs.append((MEDIAN_HEADLINE, *SUMMARIES[HEADLINE], "median"))
                for name, kind, metric, how in specs:
                    keys = cells(
                        model,
                        kind,
                        dataset=group if scope == "dataset" else None,
                        split=group if scope == "split" else None,
                    )
                    if not keys:
                        continue
                    est, s = summarize(keys, metric, how)
                    add(scope, group, model, name, est, s)
                    if (scope, name) in (("model", HEADLINE), ("split", "nmae")):
                        ranked.setdefault((group, name), {})[model] = (est, s)

    by_input: dict[str, list[str]] = {}
    for model in models:
        if inputs is not None:
            by_input.setdefault(inputs[model], []).append(model)
    for group in ["", *(s for s in splits if catalog.is_ood(s))]:
        degradation: dict[str, tuple[float, np.ndarray]] = {}
        for kind in metadata.INPUTS:
            keys = [k for m in by_input.get(kind, []) for k in cells(m, "ood", split=group or None)]
            if not keys:
                continue
            for metric in INPUT_METRICS:
                est, s = summarize(keys, metric)
                add("input", group, kind, metric, est, s)
                if metric == "degradation":
                    degradation[kind] = (est, s)
        if len(degradation) == 2:
            (ce, cs), (se, ss) = degradation["composition"], degradation["structure"]
            ratio = cs / ss
            lo, hi = bootstrap.ci(ratio)
            rows.append(
                {"scope": "input", "group": group, "model": "composition", "vs": "structure"}
                | {"metric": INPUT_RATIO, "estimate": ce / se, "lo": lo, "hi": hi}
                | {"p": float(np.mean(ratio >= 1))}
            )

    headline = ranked.get(("", HEADLINE), {})
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            if a in headline and b in headline:
                lo, hi, p = bootstrap.difference_ci(headline[a][1], headline[b][1])
                rows.append(
                    {"scope": "difference", "group": "", "model": a, "vs": b, "metric": HEADLINE}
                    | {"estimate": headline[a][0] - headline[b][0], "lo": lo, "hi": hi, "p": p}
                )

    for (group, metric), by_model in ranked.items():
        for pool in (False, True):
            names = [m for m in by_model if (pools or {}).get(m, False) is pool]
            if not names:
                continue
            point = _ranks(np.array([by_model[m][0] for m in names]))
            resampled = _ranks(np.stack([by_model[m][1] for m in names]))
            for j, model in enumerate(names):
                lo_r, hi_r = _rank_ci(resampled[j])
                rows.append(
                    {"scope": "rank", "group": group, "model": model, "metric": metric}
                    | {"estimate": int(point[j]), "lo": lo_r, "hi": hi_r}
                    | {"p": float(np.mean(resampled[j] == point[j]))}
                )

    reference = ranked.get(("random", "nmae"), {})
    for (group, _), by_model in ranked.items():
        names = [m for m in models if m in by_model and m in reference]
        if group == "random" or len(names) < 3:
            continue
        point_tau = _kendall_tau(
            np.array([reference[m][0] for m in names]), np.array([by_model[m][0] for m in names])
        )
        tau = _kendall_tau(
            np.stack([reference[m][1] for m in names]), np.stack([by_model[m][1] for m in names])
        )
        lo, hi = bootstrap.ci(tau)
        rows.append(
            {"scope": "tau", "group": group, "model": "", "vs": "random", "metric": TAU}
            | {"estimate": float(point_tau), "lo": lo, "hi": hi, "p": float(np.mean(tau <= 0))}
        )
    return rows


def cell_estimates(metric_rows: Iterable[Row]) -> dict[Cell, Row]:
    """Test rows of `metrics.csv` keyed by (dataset, split, model)."""
    return {
        (str(r["dataset"]), str(r["split"]), str(r["model"])): r
        for r in metric_rows
        if r["set"] == "test"
    }


def write_if_changed(path: Path, data: bytes) -> Path:
    """Write `data` to `path` unless it already holds it (creating parents); return `path`."""
    if not path.is_file() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def write_results(
    *,
    models_dir: Path = DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    mad_path: Path = metrics.DEFAULT_OUT,
    out: Path = DEFAULT_OUT,
) -> list[Path]:
    """Score all ingested models and write the three result files to `out`; return their paths."""
    models = discover_models(models_dir)
    inputs = {m: metadata.load(models_dir, m)["input"] for m in models}
    pools = external(models_dir, models)
    metric_rows, boot_rows, samples = score_all(
        models,
        models_dir=models_dir,
        splits_dir=splits_dir,
        targets_dir=targets_dir,
        mad=metrics.read_dataset_mad(mad_path),
    )
    files = {
        "metrics.csv": csv_bytes(METRICS_COLUMNS, metric_rows),
        "bootstrap.csv": csv_bytes(BOOTSTRAP_COLUMNS, boot_rows),
        "aggregate_bootstrap.csv": csv_bytes(
            AGGREGATE_COLUMNS,
            aggregate_rows(cell_estimates(metric_rows), samples, models, inputs, pools),
        ),
    }
    return [write_if_changed(out / name, data) for name, data in files.items()]


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--targets", type=Path, default=targets.DEFAULT_OUT)
    parser.add_argument("--mad", type=Path, default=metrics.DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    paths = write_results(
        models_dir=args.models,
        splits_dir=args.splits,
        targets_dir=args.targets,
        mad_path=args.mad,
        out=args.out,
    )
    for p in paths:
        print(f"wrote {p}", file=sys.stderr)


if __name__ == "__main__":
    main()
