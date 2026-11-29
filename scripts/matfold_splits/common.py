"""Shared inputs of `find_calls.py` and `regenerate.py`: split CSVs, MatFold input, names."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

# Archive directory names (data/Zenodo/ood.tar.gz) -> canonical dataset names (oodmatbench.catalog).
DATASETS = {
    "jdft2d": "jdft2d",
    "phonons": "phonons",
    "perovskites": "perovskites",
    "gvrh": "log_gvrh",
    "kvrh": "log_kvrh",
}
# MatFold split types -> canonical split names (oodmatbench.catalog).
SPLITS = {
    "index": "random",
    "composition": "composition",
    "chemsys": "chemsys",
    "sgnum": "sgnum",
    "pointgroup": "pointgroup",
    "crystalsys": "crystalsys",
    "elements": "elements",
    "periodictablegroups": "ptgroups",
}
SETS = ("train", "validation", "test")
FRACTIONS = (0.7, 0.1, 0.2)
TOLERANCE = 0.05


def split_csv(ood_dir: Path, dataset: str, split_type: str, set_name: str) -> Path:
    """Path of one archived split CSV (top-level files, not `validated/`)."""
    return ood_dir / dataset / f"mf.index-val_{split_type}-test_0.7-0.1-0.2.{set_name}.csv"


def mat_number(ids: pd.Series) -> pd.Series:
    """`mat123` -> 123 (the MatFold row index of the material)."""
    return ids.str.removeprefix("mat").astype(int)


def archived_ids(ood_dir: Path, dataset: str, split_type: str) -> dict[str, set[int]]:
    """Row indices of the archived train/validation/test sets of one split."""
    return {
        s: set(
            mat_number(
                pd.read_csv(split_csv(ood_dir, dataset, split_type, s), usecols=["mat_index"])[
                    "mat_index"
                ]
            )
        )
        for s in SETS
    }


def matfold_input(ood_dir: Path, dataset: str) -> tuple[pd.DataFrame, dict[str, dict]]:
    """The MatFold input: all materials in `mat` order with the archived columns, and `bulk_dict`.

    The union of the `index` split's three CSVs is the full dataset; its row index equals the
    number in `mat_index`, as in the original generation (checked here).
    """
    full = pd.concat(
        [pd.read_csv(split_csv(ood_dir, dataset, "index", s)) for s in SETS], ignore_index=True
    )
    full = full.assign(_n=mat_number(full["mat_index"])).sort_values("_n", ignore_index=True)
    if not (full["_n"] == range(len(full))).all():
        raise ValueError(f"{dataset}: mat_index is not mat0..mat{len(full) - 1}")
    pairs = zip(full["mat_index"], full["structure"], strict=True)
    bulk = {m: ast.literal_eval(s) for m, s in pairs}
    return full.drop(columns="_n"), bulk
