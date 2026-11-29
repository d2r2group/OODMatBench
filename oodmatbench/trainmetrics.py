"""Train-set metrics of every run (overfit gap, SI): `results/metrics_train.csv`.

Train-set predictions are not in git (Zenodo staging, `data/Zenodo/staging/models/`, written by
`make ingest`), so this is its own step (`make train`), not part of `make results`; rerun it
before every public release (full regeneration).

Per (dataset, split, model), one row:

- models with archived train predictions (`metadata.yml` `predictions.train_set: zenodo`):
  `source` = `recomputed`, scored on every canonical train ID (`data/splits/`, targets from
  `data/targets/`), an ID the model does not predict getting the mean training target as in
  `results/metrics.csv` (`predictions.fill_missing`, share limit only; CrabNet drops its
  single-element materials);
  a prediction outside the canonical train set is an error. `n_canonical`, `n_predicted`,
  `coverage` as in `results/metrics.csv`;
- models without (`not archived`): `source` = `reported`, MAE / RMSE / R² from the run's own
  metrics file as recorded at ingestion (`models/<model>/runs.csv`, `train_mae`, `train_rmse`,
  `train_r2`; AMMExpress), counts empty; a run without a train MAE (or a model without
  `runs.csv`) is left out.

`nmae` = MAE ÷ the full-dataset MAD (`results/dataset_mad.csv`). Columns `dataset, split, model,
source, n_canonical, n_predicted, coverage, mae, rmse, r2, nmae`.

Usage: `python -m oodmatbench.trainmetrics [--models DIR] [--staging DIR] [--splits DIR]
[--targets DIR] [--results DIR]` (defaults `models`, `data/Zenodo/staging/models`, `data/splits`,
`data/targets`, `results`)
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from oodmatbench import metadata, metrics, predictions, targets
from oodmatbench.catalog import DATASETS, SPLITS
from oodmatbench.ingest import DEFAULT_STAGING, TRAIN_METRICS
from oodmatbench.scoring import (
    DEFAULT_MODELS,
    DEFAULT_OUT,
    Row,
    csv_bytes,
    discover_models,
    write_if_changed,
)
from oodmatbench.splits import DEFAULT_OUT as DEFAULT_SPLITS

COLUMNS = (
    "dataset",
    "split",
    "model",
    "source",
    "n_canonical",
    "n_predicted",
    "coverage",
    "mae",
    "rmse",
    "r2",
    "nmae",
)


def recomputed_rows(
    model: str,
    *,
    staging: Path,
    splits_dir: Path,
    targets_dir: Path,
    mad: Mapping[str, float],
    datasets: Sequence[str] = tuple(DATASETS),
) -> list[Row]:
    """Rows of `model` from its staged train predictions, every split of `datasets`."""
    rows: list[Row] = []
    for dataset in datasets:
        y = targets.read_targets(targets.target_path(targets_dir, dataset)).set_index("mat_id")
        for split in SPLITS:
            ids = (splits_dir / dataset / split / "train_ids.txt").read_text().splitlines()
            df = predictions.read(predictions.prediction_path(staging, model, dataset, split))
            got = df[df["set"] == "train"].set_index("mat_id")["y_pred"]
            stray = set(got.index) - set(ids)
            if stray:
                raise ValueError(
                    f"{model} {dataset}/{split}: not canonical train IDs: {sorted(stray)[:5]}"
                )
            t = y.loc[ids, "y_true"]
            pred = predictions.fill_missing(
                got, ids, float(t.mean()), where=f"{model} {dataset}/{split} train", max_n=None
            )
            reg = metrics.regression(t.to_numpy(), pred.to_numpy())
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "model": model,
                    "source": "recomputed",
                    "n_canonical": len(ids),
                    "n_predicted": len(got),
                    "coverage": len(got) / len(ids),
                    **reg,
                    "nmae": metrics.normalized_mae(reg["mae"], mad[dataset]),
                }
            )
    return rows


def reported_rows(model: str, models_dir: Path, mad: Mapping[str, float]) -> list[Row]:
    """Rows of `model` from the archived train metrics in its `runs.csv`, catalog order (a
    missing metric is `None`); none if it has no `runs.csv`."""
    path = models_dir / model / "runs.csv"
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        runs = {(r["dataset"], r["split"]): r for r in csv.DictReader(f)}
    rows: list[Row] = []
    for dataset in DATASETS:
        for split in SPLITS:
            run = runs.get((dataset, split), {})
            v = {m: float(run[f"train_{m}"]) for m in TRAIN_METRICS if run.get(f"train_{m}")}
            if "mae" not in v:
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "model": model,
                    "source": "reported",
                    "mae": v["mae"],
                    "rmse": v.get("rmse"),
                    "r2": v.get("r2"),
                    "nmae": metrics.normalized_mae(v["mae"], mad[dataset]),
                }
            )
    return rows


def train_rows(
    models: Sequence[str],
    *,
    models_dir: Path = DEFAULT_MODELS,
    staging: Path = DEFAULT_STAGING,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    results_dir: Path = DEFAULT_OUT,
    datasets: Sequence[str] = tuple(DATASETS),
) -> list[Row]:
    """All rows of `datasets` (see the module docstring), sorted by dataset, split, then `models`
    order."""
    mad = metrics.read_dataset_mad(results_dir / metrics.DEFAULT_OUT.name)
    rows: list[Row] = []
    for model in models:
        meta = metadata.load(models_dir, model)
        if meta["predictions"]["train_set"] == "zenodo":
            rows += recomputed_rows(
                model,
                staging=staging,
                splits_dir=splits_dir,
                targets_dir=targets_dir,
                mad=mad,
                datasets=datasets,
            )
        else:
            rows += [r for r in reported_rows(model, models_dir, mad) if r["dataset"] in datasets]
    d, s, m = list(DATASETS), list(SPLITS), list(models)
    return sorted(
        rows,
        key=lambda r: (
            d.index(str(r["dataset"])),
            s.index(str(r["split"])),
            m.index(str(r["model"])),
        ),
    )


def write_train_metrics(
    *,
    models_dir: Path = DEFAULT_MODELS,
    staging: Path = DEFAULT_STAGING,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    results_dir: Path = DEFAULT_OUT,
) -> Path:
    """Write `results/metrics_train.csv` for every ingested model; return its path."""
    rows = train_rows(
        discover_models(models_dir),
        models_dir=models_dir,
        staging=staging,
        splits_dir=splits_dir,
        targets_dir=targets_dir,
        results_dir=results_dir,
    )
    return write_if_changed(results_dir / "metrics_train.csv", csv_bytes(COLUMNS, rows))


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--staging", type=Path, default=DEFAULT_STAGING)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--targets", type=Path, default=targets.DEFAULT_OUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    path = write_train_metrics(
        models_dir=args.models,
        staging=args.staging,
        splits_dir=args.splits,
        targets_dir=args.targets,
        results_dir=args.results,
    )
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
