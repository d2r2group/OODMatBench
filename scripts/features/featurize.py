"""Per-material feature tables for the split diagnostics (`oodmatbench.diagnostics`).

For every material of the canonical dataset (`data/targets/<dataset>.csv.gz`) computes one of

- `magpie`: matminer's `ElementProperty` "magpie" preset (132 composition features) of the
  material's composition (the target table's reduced formula; sodium nitride's `NaN` is kept as a
  string, I12, and parses as Na N). Computed once per distinct composition;
- `sitestats`: matminer's `SiteStatsFingerprint` "CrystalNNFingerprint_ops" preset (122 structure
  features) of the Matbench structure (`data/Zenodo/cache/matbench/`, row `n` = `mat<n>`, checked
  by `oodmatbench.targets`). Slow: ≈0.03 s per structure on log_gvrh, ≈0.6 s on mp_e_form (≈4-5 h
  for all datasets on 10 processes; the whole Matbench JSON is loaded, several GB for mp_*).

and writes `<out>/<dataset>.<kind>.npz` with `mat_id` (in target-table order), `X` (float64,
one row per material; NaN where matminer returns NaN or fails) and `columns` (feature names).

Needs this directory's pinned environment (`requirements.txt`, Python 3.12):

    uv venv -p 3.12 .venv-features
    uv pip install -p .venv-features -r scripts/features/requirements.txt

Usage: python scripts/features/featurize.py --kind magpie|sitestats [--targets data/targets]
       [--matbench data/Zenodo/cache/matbench] [--out data/Zenodo/cache/features]
       [--datasets jdft2d,...] [--workers 8]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATASETS = ("jdft2d", "phonons", "log_gvrh", "log_kvrh", "perovskites", "mp_gap", "mp_e_form")
KINDS = ("magpie", "sitestats")
CHUNK = 200


def _featurizer(kind: str) -> Any:
    warnings.filterwarnings("ignore")
    if kind == "magpie":
        from matminer.featurizers.composition import ElementProperty

        return ElementProperty.from_preset("magpie")
    from matminer.featurizers.structure import SiteStatsFingerprint

    return SiteStatsFingerprint.from_preset("CrystalNNFingerprint_ops")


def _labels(kind: str) -> list[str]:
    labels: list[str] = _featurizer(kind).feature_labels()
    return labels


def _chunk(args: tuple[str, list[Any]]) -> tuple[np.ndarray, int]:
    """Features of one chunk of compositions (strings) or structures (dicts); failures -> NaN."""
    kind, items = args
    from pymatgen.core import Composition, Structure

    featurizer = _featurizer(kind)
    n = len(featurizer.feature_labels())
    out = np.full((len(items), n), np.nan)
    failed = 0
    for i, item in enumerate(items):
        try:
            obj = Composition(item) if kind == "magpie" else Structure.from_dict(item)
            out[i] = np.asarray(featurizer.featurize(obj), dtype=float)
        except Exception:
            failed += 1
    return out, failed


def _run(kind: str, items: list[Any], workers: int) -> tuple[np.ndarray, int]:
    chunks = [(kind, items[i : i + CHUNK]) for i in range(0, len(items), CHUNK)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_chunk, chunks))
    width = len(_labels(kind))
    x = np.vstack([r[0] for r in results]) if results else np.empty((0, width))
    return x, sum(r[1] for r in results)


def _structures(path: Path, rows: list[int]) -> list[dict[str, Any]]:
    """Structure dicts of the Matbench JSON (pandas split orient) at the given rows."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        frame = json.load(f)
    index = {r: i for i, r in enumerate(frame["index"])}
    return [frame["data"][index[r]][0] for r in rows]


def featurize(
    dataset: str, kind: str, targets_dir: Path, matbench_dir: Path, workers: int
) -> tuple[pd.Series, np.ndarray, list[str], int]:
    """`(mat_id, X, columns, n_failed)` of one dataset."""
    table = pd.read_csv(
        targets_dir / f"{dataset}.csv.gz", dtype=str, keep_default_na=False, usecols=[0, 3]
    )
    if kind == "magpie":
        unique = sorted(set(table["composition"]))
        x_unique, failed = _run(kind, unique, workers)
        pos = {c: i for i, c in enumerate(unique)}
        x = x_unique[[pos[c] for c in table["composition"]]]
    else:
        rows = [int(m.removeprefix("mat")) for m in table["mat_id"]]
        structures = _structures(matbench_dir / f"matbench_{dataset}.json.gz", rows)
        x, failed = _run(kind, structures, workers)
    return table["mat_id"], x, _labels(kind), failed


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--targets", type=Path, default=Path("data/targets"))
    parser.add_argument("--matbench", type=Path, default=Path("data/Zenodo/cache/matbench"))
    parser.add_argument("--out", type=Path, default=Path("data/Zenodo/cache/features"))
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets.split(","):
        start = time.time()
        mat_id, x, columns, failed = featurize(
            dataset, args.kind, args.targets, args.matbench, args.workers
        )
        path = args.out / f"{dataset}.{args.kind}.npz"
        np.savez_compressed(
            path, mat_id=mat_id.to_numpy(dtype=str), X=x, columns=np.array(columns, dtype=str)
        )
        print(
            f"{path}: {x.shape[0]} x {x.shape[1]}, {failed} failed, "
            f"{np.isnan(x).any(axis=1).sum()} rows with NaN, {time.time() - start:.0f} s",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
