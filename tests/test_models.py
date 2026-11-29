"""Consistency of the committed `models/` tree (predictions, runs.csv, metadata.yml)."""

import csv
from pathlib import Path

import pytest

from oodmatbench import ingest, metadata, predictions, splitcsv
from oodmatbench.catalog import DATASETS, MODELS, SPLITS

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CACHE = ROOT / splitcsv.DEFAULT_CACHE
INGESTED = sorted(p.name for p in MODELS_DIR.iterdir() if p.is_dir())
GRID = [(d, s) for d in DATASETS for s in SPLITS]


def test_ingested_models_are_known() -> None:
    assert INGESTED, "models/ is empty"
    assert set(INGESTED) <= set(MODELS)
    assert set(INGESTED) == set(ingest.SOURCES)


@pytest.mark.parametrize("model", INGESTED)
def test_metadata(model: str) -> None:
    meta = metadata.load(MODELS_DIR, model)
    assert (meta["predictions"]["train_set"] == "not archived") == (model == "AMMExpress")


@pytest.mark.parametrize("model", INGESTED)
def test_predictions_and_runs(model: str) -> None:
    with (MODELS_DIR / model / "runs.csv").open() as f:
        runs = list(csv.DictReader(f))
    assert [(r["dataset"], r["split"]) for r in runs] == GRID
    files = sorted((MODELS_DIR / model / "predictions").rglob("*.csv.gz"))
    assert len(files) == len(GRID)
    for run in runs:
        df = predictions.read(
            predictions.prediction_path(MODELS_DIR, model, run["dataset"], run["split"])
        )
        assert ("y_std" in df.columns) == (model == "CrabNet")
        counts = df["set"].value_counts().to_dict()
        assert counts == {"val": int(run["n_val"]), "test": int(run["n_test"])}
        if model != "CrabNet":
            assert run["n_val_missing"] == run["n_test_missing"] == "0"


@pytest.mark.skipif(
    not CACHE.is_dir(), reason="split cache not built (python -m oodmatbench.splitcsv)"
)
@pytest.mark.parametrize("model", INGESTED)
def test_prediction_ids_are_canonical(model: str) -> None:
    for dataset, split in GRID:
        canon = splitcsv.canonical_table(CACHE, dataset, split)
        if model == "CrabNet":  # metadata.yml `predictions.missing`: single-element compositions
            canon = canon[~canon["composition"].map(ingest.is_unary)]
        df = predictions.read(predictions.prediction_path(MODELS_DIR, model, dataset, split))
        for s in ingest.GIT_SETS:
            got = set(df.loc[df["set"] == s, "mat_id"])
            assert got == set(canon.loc[canon["set"] == s, "mat_id"]), (dataset, split, s)
