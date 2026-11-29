"""Per-material error summaries for the parity and per-element views (site and paper figures),
reduced to small tables so both read `results/` only.

Per (dataset, split, model), on the canonical test IDs as `oodmatbench.scoring` scores them (an ID
the model does not predict gets the split's mean training target), with targets from
`data/targets/`:

- `results/parity_hexbin.csv`: hexagonal-bin counts of (y_true, y_pred), the binning of matplotlib's
  `hexbin` with `GRIDSIZE` hexagons across. Each dataset has one square extent [lo, hi] for both
  axes and every split and model: the range of its targets (`data/targets/`) padded by `PAD` of
  it on each side. Predictions outside it are left out of the bins and counted instead (a few
  wild predictions would otherwise squash every panel; mp_gap reaches 21 eV for targets ≤ 9.7 eV).
  Columns `dataset, split, model, col, row, count`, nonzero bins only: the bin center is
  (lo + col · sx / 2, lo + row · sy / 2) with sx = (hi - lo) / gridsize and
  sy = (hi - lo) / int(gridsize / √3) as in matplotlib (`hex_centers`); even (col, row) pairs are
  the main lattice, odd ones the offset one;
- `results/parity_extent.csv`: `dataset, split, model, lo, hi, gridsize, n_test, n_outside`
  (`n_outside` = predictions outside [lo, hi], not binned);
- `results/element_errors.csv`: per element, the MAE over the test materials that contain it and
  that MAE ÷ the dataset MAD (`results/dataset_mad.csv`). A material counts for each of its
  elements. Columns `dataset, split, model, element, n_test, mae, nmae`, elements by atomic
  number.

Files are written only if their content changed. Usage: `python -m oodmatbench.permaterial
[--models DIR] [--splits DIR] [--targets DIR] [--mad FILE] [--out DIR]`
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from oodmatbench import metrics, targets
from oodmatbench.catalog import DATASETS, SPLITS
from oodmatbench.diagnostics import element_matrix
from oodmatbench.scoring import (
    DEFAULT_MODELS,
    DEFAULT_OUT,
    Row,
    csv_bytes,
    discover_models,
    load_split,
    write_if_changed,
)
from oodmatbench.splits import DEFAULT_OUT as DEFAULT_SPLITS

GRIDSIZE = 40
PAD = 0.05
HEXBIN_COLUMNS = ("dataset", "split", "model", "col", "row", "count")
EXTENT_COLUMNS = ("dataset", "split", "model", "lo", "hi", "gridsize", "n_test", "n_outside")
ELEMENT_COLUMNS = ("dataset", "split", "model", "element", "n_test", "mae", "nmae")

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def hex_steps(lo: float, hi: float, gridsize: int) -> tuple[float, float]:
    """Lattice steps (sx, sy) of matplotlib's `hexbin` for an integer `gridsize` on a square
    extent: `gridsize` hexagons across, int(gridsize / √3) up."""
    return (hi - lo) / gridsize, (hi - lo) / int(gridsize / math.sqrt(3))


def hex_bins(
    x: npt.ArrayLike, y: npt.ArrayLike, lo: float, hi: float, gridsize: int = GRIDSIZE
) -> tuple[IntArray, IntArray, IntArray]:
    """`(col, row, count)` of the nonzero hexagonal bins of points (`x`, `y`) in the square
    [`lo`, `hi`]², sorted by (col, row).

    Same lattice and assignment as `matplotlib.axes.Axes.hexbin(gridsize=gridsize)` on that
    extent (`hex_steps`): a point goes to the nearer of the main lattice center (even col, row)
    and the offset one (odd col, row), in units where the hexagons are regular.
    """
    if not hi > lo:
        raise ValueError(f"empty extent [{lo}, {hi}]")
    xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    sx, sy = hex_steps(lo, hi, gridsize)
    u, v = (xs - lo) / sx, (ys - lo) / sy
    i1, j1 = np.round(u), np.round(v)
    i2, j2 = np.floor(u), np.floor(v)
    d1 = (u - i1) ** 2 + 3.0 * (v - j1) ** 2
    d2 = (u - i2 - 0.5) ** 2 + 3.0 * (v - j2 - 0.5) ** 2
    main = d1 < d2
    col = np.where(main, 2 * i1, 2 * i2 + 1).astype(np.int64)
    row = np.where(main, 2 * j1, 2 * j2 + 1).astype(np.int64)
    keys, count = np.unique(np.stack([col, row], axis=1), axis=0, return_counts=True)
    return keys[:, 0], keys[:, 1], count.astype(np.int64)


def hex_centers(
    col: npt.ArrayLike, row: npt.ArrayLike, lo: float, hi: float, gridsize: int
) -> tuple[FloatArray, FloatArray]:
    """Centers of the bins `hex_bins` returns."""
    sx, sy = hex_steps(lo, hi, gridsize)
    return (
        lo + np.asarray(col, dtype=float) * sx / 2,
        lo + np.asarray(row, dtype=float) * sy / 2,
    )


def extent(y: npt.ArrayLike) -> tuple[float, float]:
    """The parity extent [lo, hi] of a dataset's targets `y`: their range padded by `PAD` of it
    on each side."""
    ys = np.asarray(y, dtype=float)
    pad = PAD * float(ys.max() - ys.min())
    return float(ys.min()) - pad, float(ys.max()) + pad


def split_test_predictions(
    dataset: str,
    models: Sequence[str],
    y_true: pd.Series,
    *,
    models_dir: Path = DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
) -> list[tuple[str, list[str], dict[str, FloatArray]]]:
    """Per split of `dataset` (catalog order): its canonical test IDs and each model's
    predictions of them (fallback-filled as scored), `y_true` the targets by `mat_id`."""
    out = []
    for split in SPLITS:
        data = load_split(
            dataset, split, models, y_true, models_dir=models_dir, splits_dir=splits_dir
        )
        preds = {m: data.filled(m, "test").to_numpy(dtype=float) for m in models}
        out.append((split, data.ids["test"], preds))
    return out


def element_errors(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike, elements: pd.DataFrame
) -> pd.DataFrame:
    """Per element (column of the 0/1 materials-by-elements matrix `elements`, rows aligned with
    `y_true`), `n_test` and `mae` over the materials that contain it; elements in no material
    left out."""
    err = np.abs(np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float))
    m = elements.to_numpy(dtype=float)
    n = m.sum(axis=0)
    keep = n > 0
    return pd.DataFrame(
        {
            "element": elements.columns[keep],
            "n_test": n[keep].astype(int),
            "mae": (err @ m)[keep] / n[keep],
        }
    )


def permaterial_tables(
    models: Sequence[str],
    *,
    models_dir: Path = DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    mad: dict[str, float],
    datasets: Sequence[str] = tuple(DATASETS),
    gridsize: int = GRIDSIZE,
) -> dict[str, bytes]:
    """CSV bytes of the three files (see the module docstring), keyed by file name."""
    hexbins: list[Row] = []
    extents: list[Row] = []
    elements: list[Row] = []
    for dataset in datasets:
        table = targets.read_targets(targets.target_path(targets_dir, dataset)).set_index("mat_id")
        el = element_matrix(table.reset_index()).set_axis(table.index)
        tests = split_test_predictions(
            dataset, models, table["y_true"], models_dir=models_dir, splits_dir=splits_dir
        )
        lo, hi = extent(table["y_true"].to_numpy(dtype=float))
        for split, ids, preds in tests:
            t = table.loc[ids, "y_true"].to_numpy(dtype=float)
            sub = el.loc[ids]
            for model, p in preds.items():
                key = {"dataset": dataset, "split": split, "model": model}
                inside = (p >= lo) & (p <= hi)
                extents.append(
                    key
                    | {"lo": lo, "hi": hi, "gridsize": gridsize}
                    | {"n_test": len(p), "n_outside": int((~inside).sum())}
                )
                col, row, count = hex_bins(t[inside], p[inside], lo, hi, gridsize)
                hexbins += [
                    key | {"col": int(c), "row": int(r), "count": int(k)}
                    for c, r, k in zip(col, row, count, strict=True)
                ]
                errs = element_errors(t, p, sub)
                elements += [
                    key
                    | {
                        "element": e,
                        "n_test": int(n),
                        "mae": float(a),
                        "nmae": float(a) / mad[dataset],
                    }
                    for e, n, a in zip(errs["element"], errs["n_test"], errs["mae"], strict=True)
                ]
    return {
        "parity_hexbin.csv": csv_bytes(HEXBIN_COLUMNS, hexbins),
        "parity_extent.csv": csv_bytes(EXTENT_COLUMNS, extents),
        "element_errors.csv": csv_bytes(ELEMENT_COLUMNS, elements),
    }


def write_permaterial(
    *,
    models_dir: Path = DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    mad_path: Path = metrics.DEFAULT_OUT,
    out: Path = DEFAULT_OUT,
) -> list[Path]:
    """Write the three files to `out` for every ingested model; return their paths."""
    files = permaterial_tables(
        discover_models(models_dir),
        models_dir=models_dir,
        splits_dir=splits_dir,
        targets_dir=targets_dir,
        mad=metrics.read_dataset_mad(mad_path),
    )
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
    paths = write_permaterial(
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
