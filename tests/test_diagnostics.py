import csv
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from oodmatbench import bootstrap, diagnostics, metrics, scoring, splits, targets
from oodmatbench.catalog import DATASETS, DUPLICATE_TEST_SETS, SETS, SPLITS

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / splits.DEFAULT_OUT
TARGETS_DIR = ROOT / targets.DEFAULT_OUT
RESULTS = ROOT / scoring.DEFAULT_OUT
FEATURES_DIR = ROOT / diagnostics.DEFAULT_FEATURES
GRID = [(d, s) for d in DATASETS for s in SPLITS]
# Train + val materials with a held-out element (I13).
ELEMENT_LEAKS = {"log_gvrh": 998, "log_kvrh": 1366, "mp_e_form": 49963}


def _results(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name, keep_default_na=False, na_values=[""])


def _records(name: str) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in r.items()} for r in _results(name).to_dict("records")]


def _lines(dataset: str, split: str, name: str) -> list[str]:
    return (SPLITS_DIR / dataset / split / name).read_text().splitlines()


def test_wasserstein() -> None:
    rng = np.random.default_rng(0)
    u = rng.normal(size=200)
    assert diagnostics.wasserstein(u, u) == 0
    assert diagnostics.wasserstein(u, u + 2.5) == pytest.approx(2.5)
    assert diagnostics.wasserstein([0, 1], [0, 0, 3]) == pytest.approx(5 / 6)  # = scipy
    assert diagnostics.wasserstein([1, 2], [5]) == diagnostics.wasserstein([5], [2, 1])
    with pytest.raises(ValueError, match="empty"):
        diagnostics.wasserstein([], [1.0])


def test_standardize() -> None:
    x = np.array([[1.0, 5.0, np.nan, 0.0], [3.0, 5.0, np.nan, np.nan], [5.0, 5.0, np.nan, 3.0]])
    z = diagnostics.standardize(x)
    assert z.shape == (3, 2)  # constant and all-NaN columns dropped
    assert np.allclose(z.mean(axis=0), 0) and np.allclose(z.std(axis=0), 1)
    assert z[1, 1] == 0  # NaN -> column mean


def test_knn_distance() -> None:
    rng = np.random.default_rng(1)
    q, r = rng.normal(size=(700, 4)), rng.normal(size=(50, 4))  # 700 > one chunk
    naive = np.sort(np.linalg.norm(q[:, None] - r[None], axis=2), axis=1)[:, :3].mean(axis=1)
    assert np.allclose(diagnostics.knn_distance(q, r, k=3), naive)
    assert np.allclose(diagnostics.knn_distance(r, r, k=1), 0, atol=1e-6)
    with pytest.raises(ValueError, match="k = 51"):
        diagnostics.knn_distance(q, r, k=51)
    with pytest.raises(ValueError, match="shapes"):
        diagnostics.knn_distance(q, r[:, :3])


def test_material_labels() -> None:
    table = pd.DataFrame(
        {
            "composition": ["Fe2O3", "NaN"],
            "sgnum": ["R-3c", "P6/mmm"],
            "elements": ["Fe O", "N Na"],
        }
    )
    assert bootstrap.material_labels(table, "chemsys") == [{"Fe-O"}, {"N-Na"}]
    assert bootstrap.material_labels(table, "composition") == [{"Fe2O3"}, {"NaN"}]
    assert bootstrap.material_labels(table, "sgnum") == [{"R-3c"}, {"P6/mmm"}]
    assert bootstrap.material_labels(table, "elements") == [{"Fe", "O"}, {"N", "Na"}]
    assert bootstrap.material_labels(table, "ptgroups") == [
        {"group8", "group16"},
        {"group1", "group15"},
    ]
    with pytest.raises(ValueError, match="random"):
        bootstrap.material_labels(table, "random")


def test_element_order() -> None:
    assert len(diagnostics.ELEMENTS) == len(set(diagnostics.ELEMENTS)) == 118
    assert set(diagnostics.ELEMENTS) == set(bootstrap.PT_GROUP)
    assert diagnostics.ELEMENTS[25] == "Fe"


def test_committed_diagnostics_match_jdft2d() -> None:
    tables = diagnostics.diagnostics_tables(
        SPLITS_DIR,
        TARGETS_DIR,
        metrics.read_dataset_mad(RESULTS / "dataset_mad.csv"),
        datasets=["jdft2d"],
    )
    for name, data in tables.items():
        committed = (RESULTS / name).read_text().splitlines()
        mine = data.decode().splitlines()
        assert committed[0] == mine[0]
        assert [r for r in committed if r.startswith("jdft2d,")] == mine[1:], name


def test_split_stats() -> None:
    s = _results("split_stats.csv")
    rows = _records("split_stats.csv")
    assert [(r["dataset"], r["split"]) for r in rows] == GRID
    for r in rows:
        where = (r["dataset"], r["split"])
        for name in SETS:
            assert r[f"n_{name}"] == len(_lines(*where, f"{name}_ids.txt"))
        duplicate = r["duplicate_of"] if isinstance(r["duplicate_of"], str) else None
        assert duplicate == DUPLICATE_TEST_SETS.get(where)
        if r["split"] == "random":
            assert math.isnan(r["n_held_out_groups"]) and math.isnan(
                r["trainval_held_out_fraction"]
            )
            continue
        if r["split"] in ("composition", "chemsys"):
            assert r["test_composition_in_train"] == 0
        leaky = r["split"] == "elements" and r["dataset"] in ELEMENT_LEAKS
        leak = round(r["trainval_held_out_fraction"] * (r["n_train"] + r["n_val"]))
        assert leak == (ELEMENT_LEAKS[r["dataset"]] if leaky else 0), where
        if r["split"] in ("elements", "ptgroups"):
            assert r["test_unseen_element_fraction"] == (0 if leaky else 1), where
            assert (r["test_rarest_element_train_fraction"] > 0) == leaky, where
    assert np.allclose(s["target_w1_mad"] * s["dataset"].map(_mad()), s["target_w1"])
    assert (s["target_w1"] >= s["target_offset"].abs() - 1e-12).all()  # W1 ≥ |mean shift|


def _mad() -> dict[str, float]:
    return metrics.read_dataset_mad(RESULTS / "dataset_mad.csv")


def test_held_out_groups_table() -> None:
    g = _results("held_out_groups.csv").astype({"group": str})
    for dataset, split in GRID:
        rows = g[(g["dataset"] == dataset) & (g["split"] == split)]
        if split == "random":
            assert rows.empty
            continue
        assert rows["group"].tolist() == _lines(dataset, split, "held_out_groups.txt")
        assert (rows["n_test"] > 0).all()
        n_test = len(_lines(dataset, split, "test_ids.txt"))
        if split in bootstrap.SINGLE_LABEL:
            assert rows["n_test"].sum() == n_test
        leaky = split == "elements" and dataset in ELEMENT_LEAKS
        assert (rows["n_trainval"] > 0).any() == leaky


def test_element_frequency_table() -> None:
    e = _results("element_frequency.csv")
    stats = {(r["dataset"], r["split"]): r for r in _records("split_stats.csv")}
    for dataset, split in GRID:
        rows = e[(e["dataset"] == dataset) & (e["split"] == split)]
        n_train, n_test = stats[dataset, split]["n_train"], stats[dataset, split]["n_test"]
        assert np.allclose(rows["train_fraction"] * n_train, rows["n_train"])
        assert np.allclose(rows["test_fraction"] * n_test, rows["n_test"])
        held = set(rows.loc[rows["held_out"] == 1, "element"])
        if split == "elements":
            assert held == set(_lines(dataset, split, "held_out_groups.txt"))
        else:
            assert not held
        order = [diagnostics.ELEMENTS.index(x) for x in rows["element"]]
        assert order == sorted(order)
        unseen = ((rows["n_train"] == 0) & (rows["n_test"] > 0)).sum()
        assert unseen == stats[dataset, split]["n_unseen_elements"]


def _fake_cache(features_dir: Path, dataset: str, features: str, n_features: int = 6) -> None:
    mat_ids = targets.read_targets(targets.target_path(TARGETS_DIR, dataset))["mat_id"]
    rng = np.random.default_rng(2)
    x = rng.normal(size=(len(mat_ids), n_features))
    x[:, 0] = 1.0  # constant: dropped
    x[3, 1] = np.nan
    features_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        diagnostics.feature_path(features_dir, dataset, features),
        mat_id=mat_ids.to_numpy(dtype=str)[::-1],  # order must not matter
        X=x[::-1],
        columns=np.array([f"f{i}" for i in range(n_features)]),
    )


def test_distance_table_merges_feature_sets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no feature set cached"):
        diagnostics.distance_table([], SPLITS_DIR, TARGETS_DIR, tmp_path, datasets=["jdft2d"])
    _fake_cache(tmp_path, "jdft2d", "sitestats")
    old = {c: "x" for c in diagnostics.DISTANCE_COLUMNS} | {
        "dataset": "jdft2d",
        "split": "random",
        "features": "magpie",
    }
    stale = old | {"features": "sitestats"}
    data = diagnostics.distance_table(
        [stale, old], SPLITS_DIR, TARGETS_DIR, tmp_path, datasets=["jdft2d"]
    )
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    assert rows[0] == old  # magpie (no cache here) kept, sorted first
    fresh = rows[1:]
    assert [r["split"] for r in fresh] == list(SPLITS)
    assert all(r["features"] == "sitestats" and r["n_features"] == "5" for r in fresh)
    assert all(r["val_mean"] != "x" for r in fresh)
    for r in fresh:
        ratio = float(r["test_mean"]) / float(r["val_mean"])
        assert float(r["test_val_ratio"]) == pytest.approx(ratio)


def test_read_features_missing(tmp_path: Path) -> None:
    _fake_cache(tmp_path, "jdft2d", "magpie")
    path = diagnostics.feature_path(tmp_path, "jdft2d", "magpie")
    assert diagnostics.read_features(path, ["mat0", "mat1"]).shape == (2, 6)
    with pytest.raises(ValueError, match="no features for 1"):
        diagnostics.read_features(path, ["mat0", "mat999999"])


def test_split_distance_table() -> None:
    d = _results("split_distance.csv")
    assert set(d["features"]) <= set(diagnostics.FEATURES)
    for features, rows in d.groupby("features", sort=False):
        assert list(zip(rows["dataset"], rows["split"], strict=True)) == GRID, features
    assert (d["k"] == diagnostics.K).all()
    assert np.allclose(d["test_val_ratio"], d["test_mean"] / d["val_mean"])


@pytest.mark.skipif(
    not diagnostics.feature_path(FEATURES_DIR, "jdft2d", "magpie").is_file(),
    reason="Magpie features not built (make features)",
)
def test_committed_distances_match_jdft2d() -> None:
    # BLAS sums in a machine-dependent order: compare to 1e-9, not bitwise.
    mine = diagnostics.distance_rows("jdft2d", "magpie", SPLITS_DIR, TARGETS_DIR, FEATURES_DIR)
    d = _results("split_distance.csv")
    committed = d[(d["dataset"] == "jdft2d") & (d["features"] == "magpie")].to_dict("records")
    assert len(committed) == len(mine)
    for theirs, row in zip(committed, mine, strict=True):
        for c in diagnostics.DISTANCE_COLUMNS:
            expected = (
                theirs[c] if isinstance(theirs[c], str) else pytest.approx(theirs[c], rel=1e-9)
            )
            assert row[c] == expected, (row["split"], c)
