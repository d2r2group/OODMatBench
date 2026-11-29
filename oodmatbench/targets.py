"""Per-material targets, Matbench IDs and MatFold labels: `data/targets/<dataset>.csv.gz`.

One row per material of the canonical dataset (the materials of the canonical `random` split, i.e.
the `validated/` variant where it exists), sorted by `mat` number, with columns

- `mat_id`: MatFold CSV `mat_index` (`mat<n>`, `n` = 0-based row of the Matbench dataset);
- `matbench_id`: Matbench's ID of the same material, `mb-<dataset>-<n + 1>` zero-padded as in
  `matbench.data_ops.load` (`mb-jdft2d-001`, `mb-log-gvrh-00001`, `mb-mp-e-form-000001`);
- `y_true`: the target;
- `composition`: the split CSV's composition (pymatgen reduced formula, MatFold's `composition`
  label; the original CSVs' value, so sodium nitride is `NaN`, I12: read with
  `keep_default_na=False`, as `read_targets` does);
- `sgnum`, `pointgroup`, `crystalsys`: MatFold's symmetry labels (pymatgen `SpacegroupAnalyzer`,
  symprec 0.1; `sgnum` is the space-group symbol, e.g. `P4/nmm`, as in MatFold);
- `elements`: the material's elements, sorted, joined by spaces.

The labels come from `scripts/matfold_splits/labels.py` (MatFold itself, in that directory's
pinned environment), cached in `data/Zenodo/cache/labels/`. Checks before anything is written
(`ValueError` on any failure):

- every canonical split holds the same materials (except the `ELEMENTS_ONLY` IDs, missing from one
  split) with the same targets, and the canonical compositions equal the original ones (except the
  sodium-nitride rewrite of I12);
- Matbench (`data/Zenodo/cache/matbench/matbench_<dataset>.json.gz`, `make matbench`): the original
  split holds every Matbench row exactly once as `mat<row>`, with the same target and the same
  elements as the Matbench structure;
- MatFold labels: one per material of the original split; MatFold's composition is the CSV's and
  its elements are those of the composition;
- every non-random split of the original data is MatFold's assignment under its summary: a
  material is in the test set exactly when it has a held-out label (`test_set_labels`) and no
  outlier label (elements and ptgroups: several labels per material). Outliers are the labels in
  neither `test_set_labels` nor `trainvalidation_set_labels`, which MatFold's naive branch puts
  in train unlisted; there must be none in its search branch. With one label per material
  (composition, chemsys, sgnum, pointgroup, crystalsys) the test labels are `test_set_labels`.

Usage: `python -m oodmatbench.targets [--cache DIR] [--labels DIR] [--matbench DIR] [--splits DIR]
[--out DIR]` (defaults under `data/Zenodo/cache/`, `data/splits`, `data/targets`)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oodmatbench import splitcsv, splits
from oodmatbench.catalog import DATASETS, SPLITS

DEFAULT_LABELS = Path("data/Zenodo/cache/labels")
DEFAULT_MATBENCH = Path("data/Zenodo/cache/matbench")
DEFAULT_OUT = Path("data/targets")
COLUMNS = (
    "mat_id",
    "matbench_id",
    "y_true",
    "composition",
    "sgnum",
    "pointgroup",
    "crystalsys",
    "elements",
)
LABEL_COLUMNS = (
    "mat_id",
    "composition",
    "chemsys",
    "sgnum",
    "pointgroup",
    "crystalsys",
    "elements",
    "ptgroups",
)
# Splits whose MatFold label is a set of labels per material (space-separated in the label table).
MULTI_LABEL = frozenset({"elements", "ptgroups"})
# |Δ target| allowed between canonical splits and against Matbench, relative to max |y|.
RTOL = 1e-12
MATBENCH_URL = "https://ml.materialsproject.org/projects/{name}.json.gz"

_ELEMENT = re.compile(r"[A-Z][a-z]?")


def target_path(out: Path, dataset: str) -> Path:
    """Path of the target table of `dataset`."""
    return out / f"{dataset}.csv.gz"


def read_targets(path: Path) -> pd.DataFrame:
    """Read one target table; `y_true` as float, everything else as string (`NaN` kept, I12)."""
    dtype = dict.fromkeys(COLUMNS, str) | {"y_true": float}
    return pd.read_csv(path, dtype=dtype, keep_default_na=False)


def matbench_id(dataset: str, n: int, size: int) -> str:
    """Matbench's ID of row `n` (0-based) of `dataset` with `size` rows (`matbench.data_ops`)."""
    prefix = DATASETS[dataset].matbench_name.replace("matbench", "mb").replace("_", "-")
    width = math.floor(math.log10(size)) + 1
    return f"{prefix}-{n + 1:0{width}d}"


def elements(composition: str) -> str:
    """Elements of a composition string, sorted, joined by spaces (`Fe2O3` -> `Fe O`)."""
    return " ".join(sorted(set(_ELEMENT.findall(composition))))


def matbench_rows(path: Path) -> Iterator[tuple[int, float, str]]:
    """`(row, target, elements)` of every entry of a Matbench JSON (`matbench_<name>.json.gz`).

    The file is a pandas split-orient frame (`index`, `columns`, `data` = `[structure, target]`
    rows). Entries are decoded one at a time: the decompressed text is held in memory (≈1 GB for
    mp_e_form), the decoded structures are not.
    """
    with gzip.open(path, "rt", encoding="utf-8") as f:
        text = f.read()
    dec = json.JSONDecoder()
    separators = re.compile(r"[\s,:]*")

    def skip(pos: int) -> int:
        """Position after any whitespace, commas or colons at `pos`."""
        m = separators.match(text, pos)
        assert m is not None  # the pattern matches the empty string
        return m.end()

    def value(pos: int) -> tuple[Any, int]:
        """The JSON value after any separators at `pos`, and its end."""
        result: tuple[Any, int] = dec.raw_decode(text, skip(pos))
        return result

    pos = text.index("{") + 1
    index: list[int] | None = None
    while text[skip(pos)] != "}":
        key, pos = value(pos)
        if key != "data":
            obj, pos = value(pos)
            if key == "index":
                index = list(obj)
            continue
        if index is None:
            raise ValueError(f"{path}: `data` before `index`")
        pos = text.index("[", pos) + 1
        for row in index:
            (structure, y), pos = value(pos)
            species = {sp["element"] for site in structure["sites"] for sp in site["species"]}
            yield row, float(y), " ".join(sorted(species))
        pos = text.index("]", pos) + 1


def _check_matbench(dataset: str, raw: pd.DataFrame, path: Path) -> int:
    """Check the original split against Matbench; return the Matbench dataset size."""
    if not path.is_file():
        raise ValueError(f"{path} missing; download it (make matbench) from {MATBENCH_URL}")
    y_split = dict(zip(raw["mat_id"], raw["y_true"], strict=True))
    comp = dict(zip(raw["mat_id"], raw["composition"], strict=True))
    tol = RTOL * raw["y_true"].abs().max()
    n = 0
    for row, y, els in matbench_rows(path):
        mat_id = f"mat{row}"
        if row != n or mat_id not in y_split:
            raise ValueError(f"{dataset}: Matbench row {row} is not {mat_id} of the split")
        if abs(y_split[mat_id] - y) > tol:
            raise ValueError(f"{dataset}: target of {mat_id} differs from Matbench row {row}")
        if elements(comp[mat_id]) != els:
            raise ValueError(f"{dataset}: elements of {mat_id} differ from Matbench row {row}")
        n += 1
    if n != len(raw):
        raise ValueError(f"{dataset}: Matbench has {n} rows, the split {len(raw)}")
    return n


def _read_labels(path: Path, raw: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """MatFold's labels of every material of the original split, checked against its CSV."""
    labels = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(labels.columns) != LABEL_COLUMNS:
        raise ValueError(f"{path}: columns {list(labels.columns)}, expected {list(LABEL_COLUMNS)}")
    if labels["mat_id"].duplicated().any() or set(labels["mat_id"]) != set(raw["mat_id"]):
        raise ValueError(f"{dataset}: labels do not cover the split's materials exactly once")
    labels = labels.set_index("mat_id").loc[raw["mat_id"]]
    if (labels["composition"].to_numpy() != raw["composition"].to_numpy()).any():
        raise ValueError(f"{dataset}: MatFold composition differs from the split CSV's")
    matfold_elements = labels["elements"].map(lambda e: " ".join(sorted(e.split())))
    if (matfold_elements.to_numpy() != raw["composition"].map(elements).to_numpy()).any():
        raise ValueError(f"{dataset}: MatFold elements differ from the composition's")
    return labels


def _label_sets(labels: pd.Series, split: str) -> Iterable[set[str]]:
    if split in MULTI_LABEL:
        return (set(v.split()) for v in labels)
    return ({v} for v in labels)


def check_labels(
    labels: pd.DataFrame, raw: pd.DataFrame, summary: dict[str, Any], where: str
) -> None:
    """Check per-material labels against one split's MatFold summary (module docstring).

    `labels` and `raw` hold the same materials in the same order: the whole original dataset.
    """
    split = where.rsplit("/", 1)[1]
    own = list(_label_sets(labels[split], split))
    test_labels = {str(v) for v in summary["test_set_labels"]}
    trainval_labels = {str(v) for v in summary["trainvalidation_set_labels"]}
    # MatFold's naive branch puts labels with an outlying fraction in train, unlisted, and a
    # material with any of them goes to train even if it also has a held-out label.
    outliers = set().union(*own) - trainval_labels - test_labels
    if trainval_labels & test_labels:
        raise ValueError(f"{where}: trainvalidation_set_labels and test_set_labels overlap")
    if outliers and not summary["naive_random_split_trainval_test"]:
        raise ValueError(f"{where}: labels {sorted(outliers)[:5]} in neither list")
    is_test = (raw["set"] == "test").to_numpy()
    seen_test: set[str] = set()
    for mine, test in zip(own, is_test, strict=True):
        if test != bool(mine & test_labels and not mine & outliers):
            which = "test" if test else "train/val"
            raise ValueError(f"{where}: {which} material with labels {sorted(mine)}")
        if test:
            seen_test |= mine
    if split not in MULTI_LABEL and seen_test != test_labels:
        raise ValueError(f"{where}: test labels differ from test_set_labels")


def _check_splits(cache: Path, dataset: str, canon: pd.DataFrame, raw: pd.DataFrame) -> None:
    """Canonical splits: same materials and targets as `random`; compositions as the original."""
    ids = set(canon["mat_id"])
    y = canon.set_index("mat_id")["y_true"]
    tol = RTOL * y.abs().max()
    original = raw.set_index("mat_id")["composition"]
    for split in SPLITS:
        where = f"{dataset}/{split}"
        table = splitcsv.canonical_table(cache, dataset, split)
        known = {m for m, r in splits.excluded(dataset, split).items() if r == "elements_only"}
        if set(table["mat_id"]) | known != ids or set(table["mat_id"]) & known:
            raise ValueError(f"{where}: materials differ from the canonical random split")
        if np.abs(table["y_true"].to_numpy() - y.loc[table["mat_id"]].to_numpy()).max() > tol:
            raise ValueError(f"{where}: targets differ from the canonical random split")
        rewritten = table["composition"].to_numpy() != original.loc[table["mat_id"]].to_numpy()
        if (original.loc[table.loc[rewritten, "mat_id"]] != "NaN").any():
            raise ValueError(f"{where}: compositions differ from the original split")


def build_dataset(
    dataset: str, cache: Path, labels_dir: Path, matbench_dir: Path, splits_dir: Path
) -> pd.DataFrame:
    """Check one dataset (module docstring) and return its target table."""
    raw = splitcsv.read_table(splitcsv.cache_path(cache, dataset, "random", validated=False))
    canon = splitcsv.canonical_table(cache, dataset, "random")
    _check_splits(cache, dataset, canon, raw)
    size = _check_matbench(
        dataset, raw, matbench_dir / f"{DATASETS[dataset].matbench_name}.json.gz"
    )
    labels = _read_labels(labels_dir / f"{dataset}.csv.gz", raw, dataset)
    for split in SPLITS[1:]:
        table = splitcsv.read_table(splitcsv.cache_path(cache, dataset, split, validated=False))
        summary = json.loads((splits_dir / dataset / split / "matfold.summary.json").read_text())
        check_labels(labels.loc[table["mat_id"]], table, summary, f"{dataset}/{split}")
    n = canon["mat_id"].map(splits.mat_number)
    out = pd.DataFrame(
        {
            "mat_id": canon["mat_id"].to_numpy(),
            "matbench_id": [matbench_id(dataset, i, size) for i in n],
            "y_true": canon["y_true"].to_numpy(),
            "composition": raw.set_index("mat_id").loc[canon["mat_id"], "composition"].to_numpy(),
        }
    )
    lab = labels.loc[canon["mat_id"]]
    for col in ("sgnum", "pointgroup", "crystalsys"):
        out[col] = lab[col].to_numpy()
    out["elements"] = out["composition"].map(elements)
    return out.iloc[n.argsort(kind="stable").to_numpy()].reset_index(drop=True)


def to_bytes(table: pd.DataFrame) -> bytes:
    """Gzipped CSV of a target table (`repr` floats, gzip mtime 0: byte-reproducible)."""
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(COLUMNS)
    for row in table[list(COLUMNS)].itertuples(index=False):
        w.writerow((*row[:2], repr(float(row[2])), *row[3:]))
    return gzip.compress(text.getvalue().encode(), mtime=0)


def write_targets(
    cache: Path = splitcsv.DEFAULT_CACHE,
    labels_dir: Path = DEFAULT_LABELS,
    matbench_dir: Path = DEFAULT_MATBENCH,
    splits_dir: Path = splits.DEFAULT_OUT,
    out: Path = DEFAULT_OUT,
    datasets: Iterable[str] = tuple(DATASETS),
) -> list[Path]:
    """Check every dataset, then write its target table under `out`; return the paths written."""
    files = {
        target_path(out, d): to_bytes(build_dataset(d, cache, labels_dir, matbench_dir, splits_dir))
        for d in datasets
    }
    out.mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        if not path.is_file() or path.read_bytes() != data:
            path.write_bytes(data)
    return list(files)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=splitcsv.DEFAULT_CACHE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--matbench", type=Path, default=DEFAULT_MATBENCH)
    parser.add_argument("--splits", type=Path, default=splits.DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    paths = write_targets(args.cache, args.labels, args.matbench, args.splits, args.out)
    print(f"wrote {len(paths)} files to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
