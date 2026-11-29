import shutil
from pathlib import Path

import pandas as pd
import pytest

from oodmatbench import metrics, predictions, scoring, splits, targets, trainmetrics
from oodmatbench.catalog import DATASETS, SPLITS
from oodmatbench.ingest import DEFAULT_STAGING

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / scoring.DEFAULT_OUT
MODELS_DIR = ROOT / scoring.DEFAULT_MODELS
SPLITS_DIR = ROOT / splits.DEFAULT_OUT
TARGETS_DIR = ROOT / targets.DEFAULT_OUT
STAGING = ROOT / DEFAULT_STAGING


def _stage(staging: Path, model: str, offset: float, drop: int = 0) -> None:
    """Train predictions y_true + `offset` for every jdft2d split, the first `drop` IDs left out."""
    y = targets.read_targets(targets.target_path(TARGETS_DIR, "jdft2d")).set_index("mat_id")
    for split in SPLITS:
        ids = (SPLITS_DIR / "jdft2d" / split / "train_ids.txt").read_text().splitlines()[drop:]
        df = pd.DataFrame(
            {"mat_id": ids, "set": "train", "y_pred": y.loc[ids, "y_true"].to_numpy() + offset}
        )
        predictions.write(df, predictions.prediction_path(staging, model, "jdft2d", split))


def test_recomputed_rows(tmp_path: Path) -> None:
    _stage(tmp_path, "coGN", 2.0, drop=4)
    rows = trainmetrics.recomputed_rows(
        "coGN",
        staging=tmp_path,
        splits_dir=SPLITS_DIR,
        targets_dir=TARGETS_DIR,
        mad={"jdft2d": 4.0},
        datasets=["jdft2d"],
    )
    assert [r["split"] for r in rows] == list(SPLITS)
    y = targets.read_targets(targets.target_path(TARGETS_DIR, "jdft2d")).set_index("mat_id")
    for r in rows:
        ids = (SPLITS_DIR / "jdft2d" / str(r["split"]) / "train_ids.txt").read_text().split()
        t = y.loc[ids, "y_true"]
        # the 4 dropped IDs get the train mean, the rest are off by 2
        mae = (2.0 * (len(ids) - 4) + (t.iloc[:4] - t.mean()).abs().sum()) / len(ids)
        assert r["mae"] == pytest.approx(mae)
        assert r["nmae"] == pytest.approx(mae / 4.0)
        assert r["n_predicted"] == int(str(r["n_canonical"])) - 4
        assert r["source"] == "recomputed"


def test_recomputed_rows_rejects_stray_ids(tmp_path: Path) -> None:
    _stage(tmp_path, "coGN", 0.0)
    path = predictions.prediction_path(tmp_path, "coGN", "jdft2d", "random")
    df = predictions.read(path)
    test_id = (SPLITS_DIR / "jdft2d" / "random" / "test_ids.txt").read_text().split()[0]
    df.loc[0, "mat_id"] = test_id
    predictions.write(df, path)
    with pytest.raises(ValueError, match="not canonical train IDs"):
        trainmetrics.recomputed_rows(
            "coGN",
            staging=tmp_path,
            splits_dir=SPLITS_DIR,
            targets_dir=TARGETS_DIR,
            mad={"jdft2d": 1.0},
            datasets=["jdft2d"],
        )


def test_reported_rows_from_runs_csv(tmp_path: Path) -> None:
    runs = pd.DataFrame(
        {
            "dataset": ["jdft2d"] * 3,
            "split": ["random", "chemsys", "sgnum"],
            "train_mae": [10.0, None, 5.0],
            "train_rmse": [20.0, 20.0, None],
            "train_r2": [0.9, 0.8, None],
        }
    )
    (tmp_path / "AMMExpress").mkdir()
    runs.to_csv(tmp_path / "AMMExpress" / "runs.csv", index=False)
    rows = trainmetrics.reported_rows("AMMExpress", tmp_path, {"jdft2d": 5.0})
    # catalog order; a run without a train MAE (chemsys) is left out
    assert [(r["split"], r["mae"], r["nmae"]) for r in rows] == [
        ("random", 10.0, 2.0),
        ("sgnum", 5.0, 1.0),
    ]
    assert rows[0]["rmse"] == 20.0 and rows[0]["r2"] == 0.9
    assert rows[1]["r2"] is None and rows[1]["rmse"] is None
    assert trainmetrics.reported_rows("Missing", tmp_path, {"jdft2d": 5.0}) == []


def test_committed_file_covers_the_grid() -> None:
    df = pd.read_csv(RESULTS / "metrics_train.csv")
    models = scoring.discover_models(MODELS_DIR)
    assert len(df) == len(models) * len(DATASETS) * len(SPLITS)
    rec = df[df["source"] == "recomputed"]
    assert (rec["coverage"] > 0.97).all()
    assert (df["nmae"] > 0).all()
    mad = metrics.read_dataset_mad(RESULTS / "dataset_mad.csv")
    assert (df["nmae"] * df["dataset"].map(mad)).to_numpy() == pytest.approx(df["mae"].to_numpy())


@pytest.mark.skipif(not STAGING.is_dir(), reason="train predictions not staged (make ingest)")
def test_committed_file_is_current_for_jdft2d(tmp_path: Path) -> None:
    rows = trainmetrics.train_rows(
        scoring.discover_models(MODELS_DIR),
        models_dir=MODELS_DIR,
        staging=STAGING,
        splits_dir=SPLITS_DIR,
        targets_dir=TARGETS_DIR,
        results_dir=RESULTS,
        datasets=["jdft2d"],
    )
    lines = scoring.csv_bytes(trainmetrics.COLUMNS, rows).decode().splitlines()
    committed = (RESULTS / "metrics_train.csv").read_text().splitlines()
    assert lines == [committed[0], *[x for x in committed[1:] if x.startswith("jdft2d,")]]


def test_cli_with_reported_only_model(tmp_path: Path) -> None:
    models = tmp_path / "models"
    shutil.copytree(MODELS_DIR / "AMMExpress", models / "AMMExpress")
    results = tmp_path / "results"
    results.mkdir()
    shutil.copy(RESULTS / "dataset_mad.csv", results / "dataset_mad.csv")
    trainmetrics.main(["--models", str(models), "--results", str(results)])
    df = pd.read_csv(results / "metrics_train.csv")
    committed = pd.read_csv(RESULTS / "metrics_train.csv").query("model == 'AMMExpress'")
    assert df.reset_index(drop=True).equals(committed.reset_index(drop=True))
