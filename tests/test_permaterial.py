import csv
import math
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from oodmatbench import metrics, permaterial, predictions, scoring, splits, targets

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / scoring.DEFAULT_OUT
MODELS_DIR = ROOT / scoring.DEFAULT_MODELS
SPLITS_DIR = ROOT / splits.DEFAULT_OUT
TARGETS_DIR = ROOT / targets.DEFAULT_OUT


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name, keep_default_na=False, na_values=[""])


@pytest.mark.parametrize("gridsize", [7, 40])
def test_hex_bins_match_matplotlib(gridsize: int) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    y = x + rng.normal(scale=0.6, size=4000)
    lo, hi = -4.0, 4.5
    keep = (x > lo) & (x < hi) & (y > lo) & (y < hi)
    x, y = x[keep], y[keep]
    fig, ax = plt.subplots()
    h = ax.hexbin(x, y, gridsize=gridsize, extent=(lo, hi, lo, hi), mincnt=1)
    offsets, counts = np.asarray(h.get_offsets()), np.asarray(h.get_array())
    expected = sorted(
        (round(a, 6), round(b, 6), int(c)) for (a, b), c in zip(offsets, counts, strict=True)
    )
    plt.close(fig)
    col, row, count = permaterial.hex_bins(x, y, lo, hi, gridsize)
    cx, cy = permaterial.hex_centers(col, row, lo, hi, gridsize)
    got = sorted((round(a, 6), round(b, 6), int(c)) for a, b, c in zip(cx, cy, count, strict=True))
    assert got == expected
    assert count.sum() == len(x)
    assert ((col + row) % 2 == 0).all()  # main lattice: both even, offset: both odd


def test_hex_bins_rejects_empty_extent() -> None:
    with pytest.raises(ValueError, match="empty extent"):
        permaterial.hex_bins([1.0], [1.0], 2.0, 2.0)


def test_element_errors() -> None:
    m = pd.DataFrame({"Fe": [1, 1, 0], "O": [1, 0, 1], "Zn": [0, 0, 0]})
    out = permaterial.element_errors([0.0, 0.0, 0.0], [1.0, 3.0, -5.0], m).set_index("element")
    assert list(out.index) == ["Fe", "O"]
    assert out["n_test"].tolist() == [2, 2]
    assert out["mae"].tolist() == [2.0, 3.0]


def test_committed_parity_counts_match_test_sets() -> None:
    hb = _csv("parity_hexbin.csv")
    ext = _csv("parity_extent.csv").set_index(["dataset", "split", "model"])
    test = _csv("metrics.csv").query("set == 'test'").set_index(["dataset", "split", "model"])
    binned = hb.groupby(["dataset", "split", "model"])["count"].sum()
    assert set(binned.index) == set(ext.index) == set(test.index)
    total = binned + ext["n_outside"].reindex(binned.index)
    assert (total == test["n_canonical"].reindex(binned.index)).all()
    assert (ext["n_test"].reindex(binned.index) == total).all()
    assert (hb["count"] > 0).all()
    lo = ext.groupby("dataset")["lo"]
    assert (lo.min() == lo.max()).all()


def test_committed_files_are_current_for_jdft2d() -> None:
    """Rebuilding one dataset reproduces its rows of the committed files (up to float noise)."""
    files = permaterial.permaterial_tables(
        scoring.discover_models(MODELS_DIR),
        models_dir=MODELS_DIR,
        splits_dir=SPLITS_DIR,
        targets_dir=TARGETS_DIR,
        mad=metrics.read_dataset_mad(RESULTS / "dataset_mad.csv"),
        datasets=["jdft2d"],
    )
    for name, data in files.items():
        header, *rows = data.decode().splitlines()
        committed = (RESULTS / name).read_text().splitlines()
        assert committed[0] == header
        mine = [r for r in committed[1:] if r.startswith("jdft2d,")]
        assert scoring.close(list(csv.reader(mine)), list(csv.reader(rows))), name


def test_element_errors_recomputed_from_predictions() -> None:
    """Fe in phonons `elements`, CGCNN: MAE over the test materials containing Fe."""
    dataset, split, model, element = "phonons", "elements", "CGCNN", "Fe"
    table = targets.read_targets(targets.target_path(TARGETS_DIR, dataset)).set_index("mat_id")
    ids = (SPLITS_DIR / dataset / split / "test_ids.txt").read_text().splitlines()
    df = predictions.read(predictions.prediction_path(MODELS_DIR, model, dataset, split))
    pred = df[df["set"] == "test"].set_index("mat_id")["y_pred"]
    elements = table["elements"].astype(str)
    has = [i for i in ids if element in elements[i].split()]
    mae = float(np.mean(np.abs(pred[has].to_numpy() - table.loc[has, "y_true"].to_numpy())))
    rows = _csv("element_errors.csv")
    row = rows[
        (rows["dataset"] == dataset)
        & (rows["split"] == split)
        & (rows["model"] == model)
        & (rows["element"] == element)
    ].iloc[0]
    assert row["n_test"] == len(has)
    assert row["mae"] == pytest.approx(mae, rel=1e-12)
    mad = metrics.read_dataset_mad(RESULTS / "dataset_mad.csv")[dataset]
    assert row["nmae"] == pytest.approx(mae / mad, rel=1e-12)
    assert math.isfinite(row["nmae"])
