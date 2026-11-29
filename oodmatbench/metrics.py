"""Benchmark metrics and the per-dataset normalizer `results/dataset_mad.csv`.

Per set of materials (aligned arrays of targets `y_true` and predictions `y_pred`):

- `mae`, `rmse`, `r2` (R² = 1 - SS_res / SS_tot around the set's own mean);
- `normalized_mae` = MAE / MAD, the headline metric. MAD is the mean absolute deviation of the
  target around its mean over the whole canonical dataset (`data/targets/<dataset>.csv.gz`,
  validated where present): one fixed, model-free number per dataset, so normalized MAEs are
  comparable across splits (a constant prediction of the dataset mean scores exactly 1 on the
  whole dataset, but not on a shifted test set);
- `degradation_ratio` = OOD MAE / random MAE of the same model on the same dataset;
- `dummy_mae` = MAE of the baseline that predicts the split's mean training target for every
  test material.

`score` bundles all per-split values. `write_dataset_mad` writes `results/dataset_mad.csv`
(`dataset, unit, n, mad`, `repr` floats, byte-reproducible).

Usage: `python -m oodmatbench.metrics [--targets DIR] [--out FILE]`
(defaults `data/targets`, `results/dataset_mad.csv`)
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import numpy.typing as npt

from oodmatbench import targets
from oodmatbench.catalog import DATASETS

DEFAULT_OUT = Path("results/dataset_mad.csv")
MAD_COLUMNS = ("dataset", "unit", "n", "mad")

Array = npt.ArrayLike


def _vector(values: Array, name: str) -> np.ndarray:
    """`values` as a non-empty, finite 1-D float array; `ValueError` otherwise."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name}: expected a non-empty 1-D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: non-finite values")
    return arr


def _pair(y_true: Array, y_pred: Array) -> tuple[np.ndarray, np.ndarray]:
    t, p = _vector(y_true, "y_true"), _vector(y_pred, "y_pred")
    if t.shape != p.shape:
        raise ValueError(f"y_true and y_pred differ in length: {t.size} vs {p.size}")
    return t, p


def _positive(value: float, name: str) -> float:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return value


def mae(y_true: Array, y_pred: Array) -> float:
    """Mean absolute error."""
    t, p = _pair(y_true, y_pred)
    return float(np.mean(np.abs(p - t)))


def rmse(y_true: Array, y_pred: Array) -> float:
    """Root mean squared error."""
    t, p = _pair(y_true, y_pred)
    return math.sqrt(float(np.mean((p - t) ** 2)))


def r2(y_true: Array, y_pred: Array) -> float:
    """Coefficient of determination; `ValueError` if `y_true` is constant (R² undefined)."""
    t, p = _pair(y_true, y_pred)
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    if ss_tot == 0:
        raise ValueError("r2: y_true is constant")
    return 1.0 - float(np.sum((p - t) ** 2)) / ss_tot


def regression(y_true: Array, y_pred: Array) -> dict[str, float]:
    """`{"mae", "rmse", "r2"}` of one set."""
    return {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred), "r2": r2(y_true, y_pred)}


def mad(y: Array) -> float:
    """Mean absolute deviation of `y` around its mean."""
    arr = _vector(y, "y")
    return float(np.mean(np.abs(arr - arr.mean())))


def normalized_mae(mae_value: float, mad_value: float) -> float:
    """MAE / MAD (headline metric when `mad_value` is the full-dataset MAD)."""
    return mae_value / _positive(mad_value, "mad")


def degradation_ratio(mae_ood: float, mae_random: float) -> float:
    """OOD MAE / random-split MAE of the same model and dataset (> 1: worse out of distribution)."""
    return mae_ood / _positive(mae_random, "mae_random")


def dummy_mae(y_train: Array, y_test: Array) -> float:
    """Test MAE of the dummy that predicts the mean training target for every test material."""
    t = _vector(y_test, "y_test")
    return float(np.mean(np.abs(t - _vector(y_train, "y_train").mean())))


def score(y_true: Array, y_pred: Array, *, y_train: Array, mad_value: float) -> dict[str, float]:
    """All per-split metrics of one test set: MAE, RMSE, R², normalized MAE, dummy MAE.

    `y_train` holds the split's training targets (for the dummy); `mad_value` the dataset's MAD.
    """
    out = regression(y_true, y_pred)
    out["nmae"] = normalized_mae(out["mae"], mad_value)
    out["dummy_mae"] = dummy_mae(y_train, y_true)
    return out


def dataset_mad(targets_dir: Path, dataset: str) -> tuple[int, float]:
    """`(n, MAD)` of the canonical dataset's targets in `targets_dir`."""
    y = targets.read_targets(targets.target_path(targets_dir, dataset))["y_true"].to_numpy(float)
    return len(y), mad(y)


def mad_table_bytes(targets_dir: Path, datasets: Iterable[str] = tuple(DATASETS)) -> bytes:
    """CSV text of `results/dataset_mad.csv` (one row per dataset, catalog order)."""
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(MAD_COLUMNS)
    for d in datasets:
        n, value = dataset_mad(targets_dir, d)
        w.writerow((d, DATASETS[d].unit, n, repr(value)))
    return text.getvalue().encode()


def read_dataset_mad(path: Path = DEFAULT_OUT) -> dict[str, float]:
    """`{dataset: MAD}` from a written `dataset_mad.csv`."""
    with path.open(newline="") as f:
        return {row["dataset"]: float(row["mad"]) for row in csv.DictReader(f)}


def write_dataset_mad(targets_dir: Path = targets.DEFAULT_OUT, out: Path = DEFAULT_OUT) -> Path:
    """Write `dataset_mad.csv` to `out` (only if its content changed); return `out`."""
    data = mad_table_bytes(targets_dir)
    if not out.is_file() or out.read_bytes() != data:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return out


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", type=Path, default=targets.DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    print(f"wrote {write_dataset_mad(args.targets, args.out)}", file=sys.stderr)


if __name__ == "__main__":
    main()
