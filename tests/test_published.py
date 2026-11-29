from pathlib import Path

import pandas as pd
import pytest

from oodmatbench import metrics, published, scoring
from oodmatbench.catalog import DATASETS, MATBENCH_REFERENCES, MODELS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / scoring.DEFAULT_OUT
PUBLISHED = ROOT / published.DEFAULT_PUBLISHED


def _doc() -> dict[str, object]:
    def fold(maes: list[float]) -> dict[str, object]:
        return {
            f"fold_{k}": {"data": {f"mb-{i}": 0.0 for i in range(k + 2)}, "scores": {"mae": m}}
            for k, m in enumerate(maes)
        }

    return {
        "tasks": {
            "matbench_mp_gap": {"results": fold([0.3, 0.1])},
            "matbench_jdft2d": {"results": fold([40.0, 50.0])},
            "matbench_dielectric": {"results": fold([1.0, 2.0])},  # not one of ours
        }
    }


def test_fold_rows() -> None:
    rows = published.fold_rows("bm", _doc())
    assert [(r["dataset"], r["fold"], r["n_test"], r["mae"]) for r in rows] == [
        ("jdft2d", 0, 2, 40.0),
        ("jdft2d", 1, 3, 50.0),
        ("mp_gap", 0, 2, 0.3),
        ("mp_gap", 1, 3, 0.1),
    ]


def test_comparison_rows() -> None:
    pub = pd.DataFrame(published.fold_rows("bm", _doc()))
    m = pd.DataFrame(
        [
            {"dataset": "jdft2d", "split": "random", "set": "test", "model": "coGN", "mae": 54.0},
            {"dataset": "jdft2d", "split": "random", "set": "val", "model": "coGN", "mae": 1.0},
            {"dataset": "jdft2d", "split": "chemsys", "set": "test", "model": "coGN", "mae": 2.0},
            {"dataset": "jdft2d", "split": "random", "set": "test", "model": "SchNet", "mae": 9.0},
        ]
    )
    boot = pd.DataFrame(
        [
            {"dataset": "jdft2d", "split": "random", "model": "coGN", "metric": "mae"}
            | {"lo": 40.0, "hi": 70.0},
            {"dataset": "jdft2d", "split": "random", "model": "coGN", "metric": "rmse"}
            | {"lo": 0.0, "hi": 1.0},
        ]
    )
    rows = published.comparison_rows(
        ["coGN", "SchNet"], m, boot, pub, {"jdft2d": 2.0}, references={"coGN": "bm"}
    )
    assert len(rows) == 1  # SchNet has no reference here
    r = rows[0]
    assert (r["mae"], r["lo"], r["hi"], r["nmae"]) == (54.0, 40.0, 70.0, 27.0)
    assert (r["published_mae"], r["published_std"]) == (45.0, 5.0)  # population std
    assert (r["published_min"], r["published_max"], r["n_folds"]) == (40.0, 50.0, 2)
    assert r["published_nmae"] == 22.5
    assert r["ratio"] == pytest.approx(1.2)
    assert r["unit"] == "meV/atom"


def test_references_are_models() -> None:
    assert set(MATBENCH_REFERENCES) == set(MODELS)


def test_committed_published_file() -> None:
    pub = pd.read_csv(PUBLISHED)
    assert set(pub["benchmark"]) == set(MATBENCH_REFERENCES.values())
    counts = pub.groupby(["benchmark", "dataset"]).size()
    assert (counts == 5).all()
    assert len(counts) == len(MATBENCH_REFERENCES) * len(DATASETS)
    sizes = pub.groupby(["benchmark", "dataset"])["n_test"].sum()
    # every material tested once over the 5 folds: the full Matbench dataset
    assert sizes.xs("matbench_v0.1_coGN")["jdft2d"] == 636
    assert (pub["mae"] > 0).all()


def test_committed_comparison_is_current() -> None:
    rows = published.comparison_rows(
        scoring.discover_models(ROOT / scoring.DEFAULT_MODELS),
        pd.read_csv(RESULTS / "metrics.csv"),
        pd.read_csv(RESULTS / "bootstrap.csv"),
        pd.read_csv(PUBLISHED),
        metrics.read_dataset_mad(RESULTS / "dataset_mad.csv"),
    )
    data = scoring.csv_bytes(published.COMPARISON_COLUMNS, rows)
    assert (RESULTS / "matbench_comparison.csv").read_bytes() == data
    df = pd.read_csv(RESULTS / "matbench_comparison.csv")
    assert ((df["lo"] <= df["mae"]) & (df["mae"] <= df["hi"])).all()
    assert (df["published_min"] <= df["published_mae"]).all()


def test_cli_writes_comparison(tmp_path: Path) -> None:
    for name in ("metrics.csv", "bootstrap.csv", "dataset_mad.csv"):
        (tmp_path / name).write_bytes((RESULTS / name).read_bytes())
    published.main(
        [
            "--results",
            str(tmp_path),
            "--published",
            str(PUBLISHED),
            "--models",
            str(ROOT / "models"),
        ]
    )
    assert (tmp_path / "matbench_comparison.csv").read_bytes() == (
        RESULTS / "matbench_comparison.csv"
    ).read_bytes()
