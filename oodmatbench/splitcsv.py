"""Slim copies of the archived MatFold split CSVs (`data/Zenodo/ood.tar.gz`), without structures.

The archive holds one CSV per (dataset, split type, set) with columns
`mat_index, structure, <target>, composition` (25 GB unpacked, almost all of it structures), plus a
`validated/` variant for log_gvrh, log_kvrh, mp_gap and mp_e_form. `build_cache` streams the
archive once and writes, per (dataset, split) and variant, one table
`mat_id, set, row, y_true, composition` (`row` = 0-based position in the set's CSV), so loaders
that need IDs, targets or the CSV row order never touch the 25 GB again.

Canonical splits are the `validated/` variant where it exists (`canonical_table`).

Usage: `python -m oodmatbench.splitcsv [--archive TAR] [--cache DIR]`
(defaults `data/Zenodo/ood.tar.gz`, `data/Zenodo/cache/split_csvs`)
"""

from __future__ import annotations

import argparse
import codecs
import csv
import gzip
import io
import re
import sys
import tarfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from oodmatbench.catalog import SETS, canonical_dataset, canonical_set, canonical_split

DEFAULT_ARCHIVE = Path("data/Zenodo/ood.tar.gz")
DEFAULT_CACHE = Path("data/Zenodo/cache/split_csvs")
COLUMNS = ("mat_id", "set", "row", "y_true", "composition")
# Datasets whose canonical splits are the `validated/` CSVs (original splits minus bad IDs).
VALIDATED = frozenset({"log_gvrh", "log_kvrh", "mp_gap", "mp_e_form"})

_MEMBER = re.compile(
    r"^(?:\./)?(?P<dataset>[^/]+)/(?P<validated>validated/)?"
    r"mf\.index-val_(?P<split>[a-z]+)-test_0\.7-0\.1-0\.2\.(?P<set>train|validation|test)\.csv$"
)
_STRUCTURE_COLUMNS = frozenset({"mat_index", "structure", "composition"})


def cache_path(cache: Path, dataset: str, split: str, *, validated: bool) -> Path:
    """Path of the slim table of one (dataset, split) and variant."""
    suffix = ".validated" if validated else ""
    return cache / dataset / f"{split}{suffix}.csv.gz"


def _rows(lines: Iterable[str]) -> list[tuple[str, str, str]]:
    """`(mat_index, target, composition)` of every row of one split CSV, in file order."""
    csv.field_size_limit(sys.maxsize)
    reader = csv.reader(lines)
    header = next(reader)
    targets = [c for c in header if c not in _STRUCTURE_COLUMNS]
    if len(targets) != 1 or not set(header) >= _STRUCTURE_COLUMNS:
        raise ValueError(f"unexpected split CSV header {header}")
    i_id, i_y, i_comp = (header.index(c) for c in ("mat_index", targets[0], "composition"))
    return [(r[i_id], r[i_y], r[i_comp]) for r in reader]


def _write_table(path: Path, by_set: dict[str, list[tuple[str, str, str]]]) -> None:
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(COLUMNS)
    for s in SETS:
        w.writerows((mat_id, s, row, y, comp) for row, (mat_id, y, comp) in enumerate(by_set[s]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))


def build_cache(archive: Path = DEFAULT_ARCHIVE, cache: Path = DEFAULT_CACHE) -> list[Path]:
    """Stream `archive` once and write every slim table to `cache`; return the paths written.

    Targets and compositions are copied as strings, so `y_true` keeps the CSV's exact digits.
    """
    tables: dict[tuple[str, str, bool], dict[str, list[tuple[str, str, str]]]] = defaultdict(dict)
    with tarfile.open(archive, "r|gz") as tar:
        for info in tar:
            m = _MEMBER.match(info.name)
            if m is None or not info.isfile():
                continue
            dataset = canonical_dataset(m["dataset"])
            split = canonical_split(m["split"])
            f = tar.extractfile(info)
            if f is None:  # pragma: no cover - regular members always have a file object
                continue
            with f:
                rows = _rows(codecs.iterdecode(f, "utf-8"))
            key = (dataset, split, m["validated"] is not None)
            tables[key][canonical_set(m["set"])] = rows
            print(f"{info.name}: {len(rows)} rows", file=sys.stderr)
    written = []
    for (dataset, split, validated), by_set in sorted(tables.items()):
        if set(by_set) != set(SETS):
            raise ValueError(f"{dataset}/{split}: sets {sorted(by_set)} in the archive")
        path = cache_path(cache, dataset, split, validated=validated)
        _write_table(path, by_set)
        written.append(path)
    return written


def read_table(path: Path) -> pd.DataFrame:
    """Read one slim table; `y_true` as float, everything else as string (`row` as int)."""
    return pd.read_csv(
        path,
        dtype={"mat_id": str, "set": str, "row": int, "y_true": float, "composition": str},
        keep_default_na=False,
    )


def canonical_table(cache: Path, dataset: str, split: str) -> pd.DataFrame:
    """The canonical split of (dataset, split): the `validated/` variant where it exists."""
    return read_table(cache_path(cache, dataset, split, validated=dataset in VALIDATED))


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    paths = build_cache(args.archive, args.cache)
    print(f"wrote {len(paths)} tables to {args.cache}")


if __name__ == "__main__":
    main()
