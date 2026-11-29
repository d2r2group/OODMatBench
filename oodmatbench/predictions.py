"""Per-material prediction files: `models/<model>/predictions/<dataset>/<split>.csv.gz`.

Columns `mat_id, set, y_pred [, y_std]`, one row per material and set, sorted by set
(train, val, test) and then by the number in `mat_id`. Val/test files live in git; train-set
predictions use the same schema but are written to the Zenodo staging tree instead.
Files are written byte-reproducibly (gzip without name or `mtime`, shortest round-trip float repr).

A model may leave canonical IDs unpredicted (materials it cannot featurize, e.g. CrabNet's
single-element compositions). Scoring then predicts the split's mean training target for them
(`fill_missing`, the train-mean dummy), so every model is scored on the full canonical set. The
fallback covers at most `MAX_FALLBACK` of a set's IDs and, in a val or test set, at most
`MAX_FALLBACK_N` of them (train predictions are optional and feed only the overfit gap).
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd

from oodmatbench.catalog import SETS

COLUMNS = ("mat_id", "set", "y_pred")
OPTIONAL_COLUMNS = ("y_std",)
# Most canonical IDs of a set a model may leave to the train-mean fallback: a share of every set
# and, for val/test sets, a count. CrabNet's largest: 2 of 61 (3.3 %, jdft2d `sgnum` val) and 252
# (mp_e_form `elements` test); train sets up to 553 (mp_e_form `pointgroup`).
MAX_FALLBACK = 0.05
MAX_FALLBACK_N = 300


def prediction_path(root: Path, model: str, dataset: str, split: str) -> Path:
    """`<root>/<model>/predictions/<dataset>/<split>.csv.gz` (`root` = `models/` or staging)."""
    return root / model / "predictions" / dataset / f"{split}.csv.gz"


def validate(df: pd.DataFrame) -> None:
    """Check `df` against the schema; raise `ValueError` on the first problem found.

    Columns are exactly `COLUMNS` plus optionally `y_std`; `set` is a known set; every `mat_id`
    is a valid ID that occurs once per set and in no other set; `y_pred` (and `y_std`) are
    numbers and finite, `y_std` non-negative.
    """
    extra = [c for c in df.columns if c not in COLUMNS + OPTIONAL_COLUMNS]
    missing = [c for c in COLUMNS if c not in df.columns]
    if extra or missing:
        raise ValueError(f"columns: missing {missing}, unexpected {extra}")
    bad_sets = set(df["set"]) - set(SETS)
    if bad_sets:
        raise ValueError(f"unknown sets {sorted(bad_sets)}")
    ids = df["mat_id"].astype(str)
    bad_ids = ~ids.str.fullmatch(r"mat[0-9]+")
    if bad_ids.any():
        raise ValueError(f"not a mat_id: {ids[bad_ids].iloc[0]!r}")
    dup = df["mat_id"].duplicated()
    if dup.any():
        raise ValueError(f"mat_id in more than one row: {sorted(set(df.loc[dup, 'mat_id']))[:5]}")
    for col in ("y_pred", *[c for c in OPTIONAL_COLUMNS if c in df.columns]):
        values = pd.to_numeric(df[col], errors="coerce")
        bad = values.isna() & df[col].notna()
        if bad.any():
            raise ValueError(f"{col} is not a number: {df.loc[bad, col].iloc[0]!r}")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"non-finite {col}")
        if col == "y_std" and (values < 0).any():
            raise ValueError("negative y_std")


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Schema column order, rows sorted by set then `mat_id` number, fresh index."""
    cols = [c for c in COLUMNS + OPTIONAL_COLUMNS if c in df.columns]
    order = {s: i for i, s in enumerate(SETS)}
    keys = pd.DataFrame(
        {"s": df["set"].map(order), "n": df["mat_id"].str[3:].astype(int)}, index=df.index
    )
    return df.loc[keys.sort_values(["s", "n"]).index, cols].reset_index(drop=True)


def write(df: pd.DataFrame, path: Path) -> None:
    """Validate, normalize and write `df` to `path` (gzip, reproducible bytes)."""
    validate(df)
    out = normalize(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    out.to_csv(text, index=False, lineterminator="\n", float_format=None)
    path.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))


def read(path: Path) -> pd.DataFrame:
    """Read and validate one prediction file."""
    df = pd.read_csv(path, dtype={"mat_id": str, "set": str}, keep_default_na=False)
    validate(df)
    return df


def fill_missing(
    pred: pd.Series,
    ids: list[str],
    fallback: float,
    *,
    where: str,
    max_n: int | None = MAX_FALLBACK_N,
) -> pd.Series:
    """`pred` (y_pred by `mat_id`) on `ids`, in their order; IDs without a prediction get
    `fallback` (the split's mean training target). `ValueError` if more than `MAX_FALLBACK` of
    `ids`, or more than `max_n` (None: no count limit, for train sets), lack one."""
    filled = pred.reindex(ids)
    missing = int(filled.isna().sum())
    limit = MAX_FALLBACK * len(ids) if max_n is None else min(MAX_FALLBACK * len(ids), max_n)
    if missing > limit:
        cap = f"{MAX_FALLBACK:.0%}" + ("" if max_n is None else f" and {max_n} IDs")
        raise ValueError(
            f"{where}: {missing} of {len(ids)} IDs without a prediction; the train-mean fallback "
            f"covers at most {cap}"
        )
    return filled.fillna(fallback)
