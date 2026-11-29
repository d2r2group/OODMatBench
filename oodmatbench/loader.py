"""Load one benchmark split: its train/val/test materials with IDs, targets and labels, cached.

`load(dataset, split)` returns set -> table (`train`, `val`, `test`) with the `data/targets/`
columns (`targets.COLUMNS`: `mat_id`, `matbench_id`, `y_true`, `composition` and the MatFold
labels), one row per canonical ID in ID file order. The ID files and the dataset's target table are
read from `source`, a checkout of the benchmark repository (default: the current directory) or the
http(s) base URL of its raw files, and cached under `cache_dir()` /
`<catalog.BENCHMARK_VERSION>/<dataset>/`, so later loads need neither. Structures are not yet
published (`STRUCTURES_NOTE`); they will come from the benchmark's Zenodo record.
"""

from __future__ import annotations

import os
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

from oodmatbench import targets
from oodmatbench.catalog import BENCHMARK_VERSION, SETS, canonical_dataset, canonical_split
from oodmatbench.metadata import URL_PATTERN

DEFAULT_SOURCE = "."
STRUCTURES_NOTE = (
    "Structures are not yet published; they will be downloadable from the benchmark's Zenodo "
    "record. Until then this loads IDs, targets and labels only."
)
TIMEOUT_S = 60


def cache_dir() -> Path:
    """`$OODMATBENCH_CACHE`, else `$XDG_CACHE_HOME/oodmatbench`, else the platform's user cache
    (`~/Library/Caches/oodmatbench` on macOS, `~/.cache/oodmatbench` elsewhere)."""
    if os.environ.get("OODMATBENCH_CACHE"):
        return Path(os.environ["OODMATBENCH_CACHE"])
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]) / "oodmatbench"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "oodmatbench"
    return Path.home() / ".cache" / "oodmatbench"


def fetch(source: str, relative: str) -> bytes:
    """Bytes of the repository file `relative` from `source` (a directory or an http(s) URL)."""
    if re.fullmatch(URL_PATTERN, source):
        url = f"{source.rstrip('/')}/{relative}"
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
            data: bytes = response.read()
        return data
    return (Path(source) / relative).read_bytes()


def _write(path: Path, data: bytes) -> None:
    """Write `data` to `path` through a temporary file, so an interrupted write leaves no file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def split_paths(dataset: str, split: str, cache: Path | None = None) -> dict[str, Path]:
    """Set -> cached table of (dataset, split) (canonical names), whether or not it exists."""
    folder = (cache or cache_dir()) / BENCHMARK_VERSION / dataset / split
    return {s: folder / f"{s}.csv" for s in SETS}


def load(
    dataset: str,
    split: str,
    *,
    source: str = DEFAULT_SOURCE,
    cache: Path | None = None,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Set -> table of (dataset, split) (aliases accepted, e.g. `matbench_log_gvrh`, `index`).

    Reads the cache unless a table is missing or `refresh`; otherwise fetches from `source`.
    `ValueError` for an unknown name or an ID without a target; `OSError` if `source` lacks a file.
    """
    dataset, split = canonical_dataset(dataset), canonical_split(split)
    paths = split_paths(dataset, split, cache)
    if refresh or not all(p.is_file() for p in paths.values()):
        target_file = paths["train"].parent.parent / "targets.csv.gz"
        if refresh or not target_file.is_file():
            _write(target_file, fetch(source, f"data/targets/{dataset}.csv.gz"))
        table = targets.read_targets(target_file).set_index("mat_id", drop=False)
        for s, path in paths.items():
            ids = fetch(source, f"data/splits/{dataset}/{split}/{s}_ids.txt").decode().split()
            unknown = [i for i in ids if i not in table.index]
            if unknown:
                raise ValueError(f"{dataset}/{split} {s}: IDs without a target, e.g. {unknown[:5]}")
            text = table.loc[ids, list(targets.COLUMNS)].to_csv(index=False, lineterminator="\n")
            _write(path, text.encode())
    dtype = dict.fromkeys(targets.COLUMNS, str) | {"y_true": float}
    return {s: pd.read_csv(p, dtype=dtype, keep_default_na=False) for s, p in paths.items()}
