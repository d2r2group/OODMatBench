"""Model-independent split diagnostics: how far each split's test set is from its train set.

Inputs are the canonical splits (`data/splits/`), the target table (`data/targets/`) and the
dataset MAD (`results/dataset_mad.csv`). `write_diagnostics` writes, per (dataset, split):

- `results/split_stats.csv`, one row per split:
  - `duplicate_of`: the split with the same test set (`catalog.DUPLICATE_TEST_SETS`), else empty;
  - `n_train`, `n_val`, `n_test`, `n_held_out_groups` (lines of `held_out_groups.txt`; empty for
    `random`, whose groups are single materials);
  - `n_test_compositions`, `test_entries_per_composition` (n_test / distinct test compositions),
    `test_composition_in_train` (fraction of test materials whose composition is also in train);
  - target shift, test vs train: `target_w1` (1-Wasserstein distance of the two target
    distributions) and `target_offset` (test mean - train mean), in target units and divided by
    the dataset MAD (`*_mad`);
  - `test_unseen_element_fraction` (test materials with an element absent from train),
    `n_unseen_elements` (such elements), `test_rarest_element_train_fraction` (mean over test
    materials of the train frequency of their rarest element; train frequency of an element =
    fraction of train materials that contain it);
  - `trainval_held_out_fraction`: fraction of train + val materials with a held-out label (MatFold
    labels as in `bootstrap.material_labels`). 0 except where MatFold's naive branch kept outlier
    materials in train (I13: log_gvrh, log_kvrh, mp_e_form `elements`); empty for `random`;
- `results/held_out_groups.csv`: every held-out group of the non-random splits with `n_test` and
  `n_trainval` (materials with that label in test, and in train + val);
- `results/element_frequency.csv`: per element in the split's train or test set, `n_train`,
  `train_fraction`, `n_test`, `test_fraction` and `held_out` (1 if it is a held-out group of an
  `elements` split).

`write_distances` writes `results/split_distance.csv`, the k-NN feature distance of the val
(random, ID reference) and test materials to train, per feature set (`FEATURES`: `magpie`
composition features, `sitestats` structure fingerprint) whose feature cache exists
(`data/Zenodo/cache/features/<dataset>.<features>.npz`, `scripts/features/featurize.py`). Features
are standardized over the whole canonical dataset (NaN -> column mean, constant columns dropped);
a material's distance is the mean Euclidean distance to its `K` nearest train materials divided
by sqrt(number of features), i.e. an RMS difference in standard deviations per feature. Columns:
`dataset, split, features, k, n_features, val_mean, val_median, test_mean, test_median,
test_val_ratio` (= test_mean / val_mean). Rows of feature sets without a cache are kept from the
existing file, so adding `sitestats` later leaves the `magpie` rows as they are.

Files are written only if their content changed. Usage: `python -m oodmatbench.diagnostics
[--distances] [--splits DIR] [--targets DIR] [--mad FILE] [--features DIR] [--out DIR]`
(`--distances`: only `split_distance.csv`; without it, the three other files)
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from oodmatbench import bootstrap, metrics, targets
from oodmatbench.catalog import DATASETS, DUPLICATE_TEST_SETS, SETS, SPLITS
from oodmatbench.scoring import DEFAULT_OUT, Row, csv_bytes, write_if_changed
from oodmatbench.splits import DEFAULT_OUT as DEFAULT_SPLITS

DEFAULT_FEATURES = Path("data/Zenodo/cache/features")
FEATURES = ("magpie", "sitestats")
K = 5
_CHUNK = 512  # query rows per block of the k-NN distance matrix
# Element symbols by atomic number (the row order of `element_frequency.csv`).
_ELEMENT_SYMBOLS = """
    H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se
    Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy
    Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf
    Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
"""
ELEMENTS: tuple[str, ...] = tuple(_ELEMENT_SYMBOLS.split())

STATS_COLUMNS = (
    "dataset",
    "split",
    "duplicate_of",
    "n_train",
    "n_val",
    "n_test",
    "n_held_out_groups",
    "n_test_compositions",
    "test_entries_per_composition",
    "test_composition_in_train",
    "target_w1",
    "target_w1_mad",
    "target_offset",
    "target_offset_mad",
    "test_unseen_element_fraction",
    "n_unseen_elements",
    "test_rarest_element_train_fraction",
    "trainval_held_out_fraction",
)
GROUP_COLUMNS = ("dataset", "split", "group", "n_test", "n_trainval")
ELEMENT_COLUMNS = (
    "dataset",
    "split",
    "element",
    "n_train",
    "train_fraction",
    "n_test",
    "test_fraction",
    "held_out",
)
DISTANCE_COLUMNS = (
    "dataset",
    "split",
    "features",
    "k",
    "n_features",
    "val_mean",
    "val_median",
    "test_mean",
    "test_median",
    "test_val_ratio",
)

FloatArray = npt.NDArray[np.float64]


def wasserstein(u: npt.ArrayLike, v: npt.ArrayLike) -> float:
    """1-Wasserstein distance of two 1-D samples: the area between their empirical CDFs.

    `ValueError` if a sample is empty.
    """
    a, b = np.sort(np.asarray(u, dtype=float)), np.sort(np.asarray(v, dtype=float))
    if a.size == 0 or b.size == 0:
        raise ValueError("wasserstein: empty sample")
    x = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, x[:-1], side="right") / a.size
    cdf_b = np.searchsorted(b, x[:-1], side="right") / b.size
    return float(np.sum(np.abs(cdf_a - cdf_b) * np.diff(x)))


def standardize(x: npt.ArrayLike) -> FloatArray:
    """Z-scored columns (NaN -> column mean; all-NaN and constant columns dropped)."""
    a = np.array(x, dtype=float)
    keep = ~np.isnan(a).all(axis=0)
    a = a[:, keep]
    mean = np.nanmean(a, axis=0)
    a = np.where(np.isnan(a), mean, a)
    std = a.std(axis=0)
    out: FloatArray = (a[:, std > 0] - mean[std > 0]) / std[std > 0]
    return out


def knn_distance(query: npt.ArrayLike, reference: npt.ArrayLike, k: int = K) -> FloatArray:
    """Mean Euclidean distance of every query row to its `k` nearest reference rows.

    `ValueError` unless both are 2-D with equal widths and 1 <= k <= len(reference).
    """
    q, r = np.asarray(query, dtype=float), np.asarray(reference, dtype=float)
    if q.ndim != 2 or r.ndim != 2 or q.shape[1] != r.shape[1]:
        raise ValueError(f"knn_distance: shapes {q.shape} and {r.shape}")
    if not 1 <= k <= len(r):
        raise ValueError(f"knn_distance: k = {k} with {len(r)} reference rows")
    r_sq = np.einsum("ij,ij->i", r, r)
    out = np.empty(len(q))
    for start in range(0, len(q), _CHUNK):
        block = q[start : start + _CHUNK]
        d2 = np.einsum("ij,ij->i", block, block)[:, None] + r_sq[None, :] - 2.0 * block @ r.T
        nearest = np.partition(d2, k - 1, axis=1)[:, :k]
        out[start : start + len(block)] = np.sqrt(np.clip(nearest, 0.0, None)).mean(axis=1)
    return out


def _ids(splits_dir: Path, dataset: str, split: str) -> dict[str, list[str]]:
    folder = splits_dir / dataset / split
    return {s: (folder / f"{s}_ids.txt").read_text().splitlines() for s in SETS}


def _held_out(splits_dir: Path, dataset: str, split: str) -> list[str]:
    return (splits_dir / dataset / split / "held_out_groups.txt").read_text().splitlines()


def _fraction(mask: npt.NDArray[np.bool_]) -> float:
    return float(mask.mean())


def split_diagnostics(
    dataset: str,
    split: str,
    table: pd.DataFrame,
    element_matrix: pd.DataFrame,
    mad: float,
    splits_dir: Path = DEFAULT_SPLITS,
) -> tuple[Row, list[Row], list[Row]]:
    """`(split_stats row, held_out_groups rows, element_frequency rows)` of one split.

    `table` is the dataset's target table and `element_matrix` its materials-by-elements 0/1
    matrix (`element_matrix`), both indexed by `mat_id`.
    """
    ids = _ids(splits_dir, dataset, split)
    train, test = table.loc[ids["train"]], table.loc[ids["test"]]
    y_train, y_test = train["y_true"].to_numpy(float), test["y_true"].to_numpy(float)
    w1 = wasserstein(y_train, y_test)
    offset = float(y_test.mean() - y_train.mean())

    m_train = element_matrix.loc[ids["train"]].to_numpy(bool)
    m_test = element_matrix.loc[ids["test"]].to_numpy(bool)
    n_el_train, n_el_test = m_train.sum(axis=0), m_test.sum(axis=0)
    freq = n_el_train / len(ids["train"])
    unseen = n_el_train == 0
    rarest = np.where(m_test, freq[None, :], np.inf).min(axis=1)

    stats: dict[str, object] = {
        "dataset": dataset,
        "split": split,
        "duplicate_of": DUPLICATE_TEST_SETS.get((dataset, split)),
        **{f"n_{s}": len(ids[s]) for s in SETS},
        "n_test_compositions": test["composition"].nunique(),
        "test_entries_per_composition": len(test) / test["composition"].nunique(),
        "test_composition_in_train": _fraction(
            test["composition"].isin(set(train["composition"])).to_numpy()
        ),
        "target_w1": w1,
        "target_w1_mad": w1 / mad,
        "target_offset": offset,
        "target_offset_mad": offset / mad,
        "test_unseen_element_fraction": _fraction(m_test[:, unseen].any(axis=1)),
        "n_unseen_elements": int((unseen & (n_el_test > 0)).sum()),
        "test_rarest_element_train_fraction": float(rarest.mean()),
    }
    held: set[str] = set()
    groups: list[Row] = []
    if split != "random":
        held_out = _held_out(splits_dir, dataset, split)
        held = set(held_out)
        stats["n_held_out_groups"] = len(held_out)
        trainval = table.loc[ids["train"] + ids["val"]]
        tv_labels = bootstrap.material_labels(trainval, split)
        in_test = Counter(g for mine in bootstrap.material_labels(test, split) for g in mine & held)
        in_tv = Counter(g for mine in tv_labels for g in mine & held)
        stats["trainval_held_out_fraction"] = sum(bool(m & held) for m in tv_labels) / len(trainval)
        groups = [
            {"dataset": dataset, "split": split, "group": g}
            | {"n_test": in_test[g], "n_trainval": in_tv[g]}
            for g in held_out
        ]
    elements: list[Row] = [
        {
            "dataset": dataset,
            "split": split,
            "element": e,
            "n_train": int(n_el_train[j]),
            "train_fraction": float(freq[j]),
            "n_test": int(n_el_test[j]),
            "test_fraction": float(n_el_test[j] / len(ids["test"])),
            "held_out": int(split == "elements" and e in held),
        }
        for j, e in enumerate(element_matrix.columns)
        if n_el_train[j] or n_el_test[j]
    ]
    return stats, groups, elements


def element_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """Materials-by-elements 0/1 matrix of a target table (columns by atomic number)."""
    m = table["elements"].str.get_dummies(sep=" ")
    return m[sorted(m.columns, key=ELEMENTS.index)]


def diagnostics_tables(
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    mad: Mapping[str, float] | None = None,
    datasets: Iterable[str] = tuple(DATASETS),
) -> dict[str, bytes]:
    """CSV text of `split_stats.csv`, `held_out_groups.csv` and `element_frequency.csv`."""
    mad = metrics.read_dataset_mad() if mad is None else mad
    stats: list[Row] = []
    groups: list[Row] = []
    elements: list[Row] = []
    for dataset in datasets:
        table = targets.read_targets(targets.target_path(targets_dir, dataset)).set_index("mat_id")
        matrix = element_matrix(table)
        for split in SPLITS:
            s, g, e = split_diagnostics(dataset, split, table, matrix, mad[dataset], splits_dir)
            stats.append(s)
            groups += g
            elements += e
    return {
        "split_stats.csv": csv_bytes(STATS_COLUMNS, stats),
        "held_out_groups.csv": csv_bytes(GROUP_COLUMNS, groups),
        "element_frequency.csv": csv_bytes(ELEMENT_COLUMNS, elements),
    }


def feature_path(features_dir: Path, dataset: str, features: str) -> Path:
    """Path of one feature cache (`scripts/features/featurize.py`)."""
    return features_dir / f"{dataset}.{features}.npz"


def read_features(path: Path, mat_ids: Iterable[str]) -> FloatArray:
    """Feature rows of `mat_ids` from one cache; `ValueError` if the cache misses any of them."""
    with np.load(path) as f:
        pos = {m: i for i, m in enumerate(f["mat_id"].tolist())}
        x = f["X"]
    wanted = list(mat_ids)
    missing = [m for m in wanted if m not in pos]
    if missing:
        raise ValueError(f"{path}: no features for {len(missing)} materials, e.g. {missing[:3]}")
    out: FloatArray = x[[pos[m] for m in wanted]].astype(float)
    return out


def distance_rows(
    dataset: str,
    features: str,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    features_dir: Path = DEFAULT_FEATURES,
    k: int = K,
) -> list[Row]:
    """`split_distance.csv` rows of one dataset and feature set (module docstring)."""
    mat_ids = targets.read_targets(targets.target_path(targets_dir, dataset))["mat_id"]
    z = standardize(read_features(feature_path(features_dir, dataset, features), mat_ids))
    z /= np.sqrt(z.shape[1])
    row_of = {m: i for i, m in enumerate(mat_ids)}
    rows: list[Row] = []
    for split in SPLITS:
        ids = _ids(splits_dir, dataset, split)
        ref = z[[row_of[m] for m in ids["train"]]]
        d = {s: knn_distance(z[[row_of[m] for m in ids[s]]], ref, k) for s in ("val", "test")}
        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "features": features,
                "k": k,
                "n_features": z.shape[1],
                "val_mean": float(d["val"].mean()),
                "val_median": float(np.median(d["val"])),
                "test_mean": float(d["test"].mean()),
                "test_median": float(np.median(d["test"])),
                "test_val_ratio": float(d["test"].mean() / d["val"].mean()),
            }
        )
    return rows


def _row_key(row: Mapping[str, object]) -> tuple[int, int, int]:
    return (
        list(DATASETS).index(str(row["dataset"])),
        FEATURES.index(str(row["features"])),
        SPLITS.index(str(row["split"])),
    )


def distance_table(
    existing: Iterable[Mapping[str, str]],
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    features_dir: Path = DEFAULT_FEATURES,
    datasets: Iterable[str] = tuple(DATASETS),
) -> bytes:
    """CSV text of `split_distance.csv`: fresh rows for every feature set cached for all
    `datasets`, `existing` rows for the others. `ValueError` if no feature set is cached."""
    datasets = list(datasets)
    cached = [
        f for f in FEATURES if all(feature_path(features_dir, d, f).is_file() for d in datasets)
    ]
    if not cached:
        raise ValueError(f"{features_dir}: no feature set cached for all datasets (make features)")
    rows: list[Row] = [r for r in existing if r["features"] not in cached]
    for features in cached:
        for d in datasets:
            rows += distance_rows(d, features, splits_dir, targets_dir, features_dir)
    return csv_bytes(DISTANCE_COLUMNS, sorted(rows, key=_row_key))


def write_diagnostics(
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    mad_path: Path = metrics.DEFAULT_OUT,
    out: Path = DEFAULT_OUT,
) -> list[Path]:
    """Write the three model-independent tables to `out`; return their paths."""
    tables = diagnostics_tables(splits_dir, targets_dir, metrics.read_dataset_mad(mad_path))
    return [write_if_changed(out / name, data) for name, data in tables.items()]


def write_distances(
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    features_dir: Path = DEFAULT_FEATURES,
    out: Path = DEFAULT_OUT,
) -> Path:
    """Write `split_distance.csv` to `out` (module docstring); return its path."""
    path = out / "split_distance.csv"
    existing: list[dict[str, str]] = []
    if path.is_file():
        with path.open(newline="") as f:
            existing = list(csv.DictReader(f))
    return write_if_changed(path, distance_table(existing, splits_dir, targets_dir, features_dir))


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--distances", action="store_true")
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--targets", type=Path, default=targets.DEFAULT_OUT)
    parser.add_argument("--mad", type=Path, default=metrics.DEFAULT_OUT)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.distances:
        paths = [write_distances(args.splits, args.targets, args.features, args.out)]
    else:
        paths = write_diagnostics(args.splits, args.targets, args.mad, args.out)
    for p in paths:
        print(f"wrote {p}", file=sys.stderr)


if __name__ == "__main__":
    main()
