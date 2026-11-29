"""Our random-split test MAE vs each model's published Matbench v0.1 MAE (sanity check of the
reproductions, SI).

- `python -m oodmatbench.published --download` (`make published`, network) reads the
  `results.json.gz` of every benchmark in `catalog.MATBENCH_REFERENCES` from the Matbench repository
  at the pinned commit `MATBENCH_COMMIT` and writes `data/matbench_published.csv`
  (`benchmark, dataset, fold, n_test, mae`): the MAE Matbench recorded for each of the 5 folds of
  each of our datasets, in the dataset's unit (`catalog.DATASETS`).
- `python -m oodmatbench.published` (part of `make results`, offline) writes
  `results/matbench_comparison.csv`, one row per ingested model with a reference and dataset:
  our `random` test MAE with its 95 % CI (`results/metrics.csv`, `results/bootstrap.csv`) and nMAE
  (÷ `results/dataset_mad.csv`), the published mean over folds (Matbench's leaderboard value), the
  standard deviation over folds (population, as Matbench reports it), the fold minimum and
  maximum, the published nMAE (÷ the same MAD) and `ratio` = ours / published mean.

The two protocols differ: Matbench scores 5-fold CV (80 % train + val, each material tested once)
of the full dataset, ours a single 70/10/20 holdout (the 4 gvrh/kvrh, 24 mp_gap and 31 mp_e_form
empty-graph IDs dropped), with each model's own settings (`models/<model>/metadata.yml`). A ratio
near 1 says the model was trained about as well as its published version, not that it matches it.

Usage: `python -m oodmatbench.published [--download] [--published FILE] [--results DIR]
[--models DIR]` (defaults `data/matbench_published.csv`, `results`, `models`)
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oodmatbench import metrics
from oodmatbench.catalog import DATASETS, MATBENCH_REFERENCES
from oodmatbench.scoring import (
    DEFAULT_MODELS,
    DEFAULT_OUT,
    Row,
    csv_bytes,
    discover_models,
    write_if_changed,
)

MATBENCH_COMMIT = "2d69448adcdad77c074ffb87619e17ac14366f39"  # main, 2026-11-19
MATBENCH_URL = (
    "https://raw.githubusercontent.com/materialsproject/matbench/{commit}/benchmarks/"
    "{benchmark}/results.json.gz"
)
DEFAULT_PUBLISHED = Path("data/matbench_published.csv")
PUBLISHED_COLUMNS = ("benchmark", "dataset", "fold", "n_test", "mae")
COMPARISON_COLUMNS = (
    "dataset",
    "model",
    "benchmark",
    "unit",
    "mae",
    "lo",
    "hi",
    "nmae",
    "published_mae",
    "published_std",
    "published_min",
    "published_max",
    "published_nmae",
    "n_folds",
    "ratio",
)


def fold_rows(benchmark: str, doc: Mapping[str, Any]) -> list[Row]:
    """`PUBLISHED_COLUMNS` rows of one parsed Matbench `results.json`: every fold of every task
    that is one of our datasets, in `catalog.DATASETS` order."""
    tasks = doc["tasks"]
    rows: list[Row] = []
    for name, ds in DATASETS.items():
        task = tasks.get(ds.matbench_name)
        if task is None:
            continue
        folds = task["results"]
        for k in sorted(folds, key=lambda f: int(f.removeprefix("fold_"))):
            fold = folds[k]
            rows.append(
                {
                    "benchmark": benchmark,
                    "dataset": name,
                    "fold": int(k.removeprefix("fold_")),
                    "n_test": len(fold["data"]),
                    "mae": float(fold["scores"]["mae"]),
                }
            )
    return rows


def download(
    benchmarks: Iterable[str] = tuple(dict.fromkeys(MATBENCH_REFERENCES.values())),
    *,
    commit: str = MATBENCH_COMMIT,
    out: Path = DEFAULT_PUBLISHED,
) -> Path:
    """Fetch every benchmark's `results.json.gz` at `commit`, write `out`; return its path."""
    rows: list[Row] = []
    for benchmark in benchmarks:
        url = MATBENCH_URL.format(commit=commit, benchmark=benchmark)
        with urllib.request.urlopen(url, timeout=120) as r:
            doc = json.loads(gzip.decompress(r.read()))
        rows += fold_rows(benchmark, doc)
    return write_if_changed(out, csv_bytes(PUBLISHED_COLUMNS, rows))


def comparison_rows(
    models: Sequence[str],
    metrics_df: pd.DataFrame,
    boot: pd.DataFrame,
    published: pd.DataFrame,
    mad: Mapping[str, float],
    references: Mapping[str, str] = MATBENCH_REFERENCES,
) -> list[Row]:
    """`COMPARISON_COLUMNS` rows (see the module docstring), datasets in catalog order, then
    models in `models` order; a model without a reference or published folds is left out."""
    test = metrics_df[(metrics_df["set"] == "test") & (metrics_df["split"] == "random")]
    ours: dict[tuple[str, str], float] = {
        (d, m): float(v)
        for d, m, v in zip(test["dataset"], test["model"], test["mae"], strict=True)
    }
    rnd = boot[(boot["split"] == "random") & (boot["metric"] == "mae")]
    ci: dict[tuple[str, str], tuple[float, float]] = {
        (d, m): (float(lo), float(hi))
        for d, m, lo, hi in zip(rnd["dataset"], rnd["model"], rnd["lo"], rnd["hi"], strict=True)
    }
    folds = published.groupby(["benchmark", "dataset"])["mae"]
    rows: list[Row] = []
    for dataset in DATASETS:
        for model in models:
            benchmark = references.get(model)
            if benchmark is None or (benchmark, dataset) not in folds.groups:
                continue
            if (dataset, model) not in ours:
                continue
            f = folds.get_group((benchmark, dataset)).to_numpy(dtype=float)
            mae = ours[dataset, model]
            pub = float(f.mean())
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "benchmark": benchmark,
                    "unit": DATASETS[dataset].unit,
                    "mae": mae,
                    "lo": ci[dataset, model][0],
                    "hi": ci[dataset, model][1],
                    "nmae": metrics.normalized_mae(mae, mad[dataset]),
                    "published_mae": pub,
                    "published_std": float(np.std(f)),
                    "published_min": float(f.min()),
                    "published_max": float(f.max()),
                    "published_nmae": metrics.normalized_mae(pub, mad[dataset]),
                    "n_folds": len(f),
                    "ratio": mae / pub,
                }
            )
    return rows


def write_comparison(
    *,
    published_path: Path = DEFAULT_PUBLISHED,
    results_dir: Path = DEFAULT_OUT,
    models_dir: Path = DEFAULT_MODELS,
) -> Path:
    """Write `results/matbench_comparison.csv` for every ingested model; return its path."""
    rows = comparison_rows(
        discover_models(models_dir),
        pd.read_csv(results_dir / "metrics.csv"),
        pd.read_csv(results_dir / "bootstrap.csv"),
        pd.read_csv(published_path),
        metrics.read_dataset_mad(results_dir / metrics.DEFAULT_OUT.name),
    )
    return write_if_changed(
        results_dir / "matbench_comparison.csv", csv_bytes(COMPARISON_COLUMNS, rows)
    )


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true", help="fetch the published fold MAEs")
    parser.add_argument("--published", type=Path, default=DEFAULT_PUBLISHED)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    args = parser.parse_args(argv)
    if args.download:
        path = download(out=args.published)
    else:
        path = write_comparison(
            published_path=args.published, results_dir=args.results, models_dir=args.models
        )
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
