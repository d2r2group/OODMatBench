"""Tests of the `oodmatbench` command line: `validate`, `score` and `load`.

The `score` of CrabNet rescores every model (≈15 s); the external-data submission is scored next
to coGN alone (≈10 s). Both are `slow`, so they start first (conftest.py).
"""

import contextlib
import gzip
import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from oodmatbench import cli, loader, predictions, scoring, splits, targets

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / scoring.DEFAULT_MODELS
SPLITS_DIR = ROOT / splits.DEFAULT_OUT
TARGETS_DIR = ROOT / targets.DEFAULT_OUT
RESULTS = ROOT / scoring.DEFAULT_OUT
SCHEMA = ROOT / "schemas" / "leaderboard.schema.json"
DIRS = ["--splits", str(SPLITS_DIR)]
SCORE_DIRS = [
    *DIRS,
    *("--targets", str(TARGETS_DIR), "--results", str(RESULTS), "--schema", str(SCHEMA)),
]


def _submit(root: Path, name: str = "Zeta", **changes: Any) -> Path:
    """`root/<name>/`: coGN's predictions and a stand-in `train.py` under a submission's metadata
    (`changes` applied)."""
    shutil.copytree(MODELS_DIR / "coGN" / "predictions", root / name / "predictions")
    (root / name / "train.py").write_text("# training code\n")
    meta = yaml.safe_load((MODELS_DIR / "coGN" / "metadata.yml").read_text())
    code = {"location": f"models/{name}/train.py"}
    meta |= {"name": name, "verified": None, "training_code": code} | changes
    (root / name / "metadata.yml").write_text(yaml.safe_dump(meta, sort_keys=False))
    return root / name


def _run(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = cli.main(args)
    return code, capsys.readouterr().out


@pytest.mark.parametrize(
    ("model", "summary"),
    [
        ("coGN", "coGN: valid; every canonical val/test ID predicted"),
        ("CrabNet", "CrabNet: valid; 3211 canonical val/test IDs in 80 sets without a prediction"),
    ],
)
def test_validate_catalog_model(
    model: str, summary: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run(["validate", str(MODELS_DIR / model), "--curated", *DIRS], capsys)
    assert code == 0 and out.startswith(summary)
    # the submission rules reject a catalog model's name (and its maintainer-set `verified`)
    code, out = _run(["validate", str(MODELS_DIR / model), *DIRS], capsys)
    assert code == 1
    assert out == f"{model}: 1 problem\n- metadata.yml: {model}: name is taken by a catalog model\n"


def test_validate_submission(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zeta = _submit(tmp_path)
    assert _run(["validate", str(zeta), *DIRS], capsys) == (
        0,
        "Zeta: valid; every canonical val/test ID predicted\n",
    )


def test_validate_finds_the_training_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `training_code` path must exist (in the model's own directory for a submission); a
    Zenodo DOI is not looked up."""
    zeta = _submit(tmp_path, training_code={"location": "models/Zeta/code/"})
    assert _run(["validate", str(zeta), *DIRS], capsys) == (
        1,
        "Zeta: 1 problem\n- metadata.yml: training_code.location models/Zeta/code/ not found\n",
    )
    zeta = _submit(tmp_path / "z", training_code={"location": "10.5281/zenodo.123"})
    assert _run(["validate", str(zeta), *DIRS], capsys)[0] == 0


def test_validate_reports_every_problem(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zeta = _submit(tmp_path, verified={"by": "me", "date": "2026-11-27", "cells": "all"})
    (zeta / "predictions" / "phonons" / "chemsys.csv.gz").unlink()
    text = gzip.decompress((zeta / "predictions/jdft2d/random.csv.gz").read_bytes()).decode()
    lines = text.splitlines()
    lines[1] = lines[1].rsplit(",", 1)[0] + ",abc"
    (zeta / "predictions/jdft2d/random.csv.gz").write_bytes(
        gzip.compress("\n".join(lines).encode())
    )
    path = predictions.prediction_path(tmp_path, "Zeta", "mp_gap", "elements")
    df = predictions.read(path)
    test = df.index[df["set"] == "test"]
    predictions.write(df.drop(test[:301]), path)  # over the 300-ID limit
    (zeta / "predictions" / "notes.txt").write_text("x")
    code, out = _run(["validate", str(zeta), *DIRS], capsys)
    assert code == 1
    head, *problems = out.splitlines()
    assert head == "Zeta: 6 problems"
    # grid order (dataset, then split) after the metadata, unexpected files last
    expected = [
        "- metadata.yml: Zeta: verified needs keys",
        "- predictions: jdft2d/random: random.csv.gz: y_pred is not a number: 'abc'",
        "- predictions: phonons/chemsys: no prediction file",
        "- predictions: mp_gap/elements test: 301 of",
        # the reason is read from the invalid metadata: `none` with missing IDs is a problem too
        "- predictions: predictions.missing is 'none', but 301 canonical",
        "- predictions: unexpected file predictions/notes.txt",
    ]
    assert len(problems) == len(expected)
    for got, want in zip(problems, expected, strict=True):
        assert got.startswith(want), got
    # `score` refuses the same submission
    assert cli.main(["score", str(zeta), *SCORE_DIRS]) == 1
    assert "not scored" in capsys.readouterr().err


def test_validate_without_predictions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "Eta").mkdir()
    code, out = _run(["validate", str(tmp_path / "Eta"), *DIRS], capsys)
    assert code == 1
    assert out.splitlines()[1:] == [
        f"- metadata.yml: no file {tmp_path / 'Eta' / 'metadata.yml'}",
        f"- predictions: no directory {tmp_path / 'Eta' / 'predictions'}",
    ]


@pytest.mark.slow
def test_score_of_ingested_model_equals_results(tmp_path: Path) -> None:
    """`oodmatbench score models/CrabNet --curated`: its report is CrabNet's committed results,
    and its Markdown (printed and written) the summary of them."""
    out = tmp_path / "score"
    args = ["score", str(MODELS_DIR / "CrabNet"), "--curated", *SCORE_DIRS]
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        assert cli.main([*args, "--models", str(MODELS_DIR), "--out", str(out)]) == 0
    md = printed.getvalue()
    report = json.loads((out / "CrabNet.json").read_text())
    committed = json.loads((RESULTS / "leaderboard.json").read_text())
    (record,) = (m for m in committed["models"] if m["name"] == "CrabNet")
    n = len(committed["models"])
    # numbers as committed up to float noise across CPU architectures (`scoring.close`)
    assert scoring.close(report["model"], record)
    for key in ("by_split", "by_dataset", "results"):
        assert scoring.close(report[key], [r for r in committed[key] if r["model"] == "CrabNet"]), (
            key
        )
    assert scoring.close(
        report["differences"],
        [d for d in committed["differences"] if "CrabNet" in (d["model"], d["vs"])],
    )
    assert report["n_pool"] == report["n_models"] == n
    assert report["overall_rank"] is None and report["stale_results"] == []
    assert sum(len(g["mat_ids"]) for g in report["missing"]) == 3211
    assert (out / "CrabNet.md").read_text() == md
    assert md.startswith("## OODMatBench v1.0: CrabNet\n")
    assert f"| OOD nMAE (headline, mean) | {record['ood_nmae']:.3g} |" in md
    assert f"without external data: {record['rank']} of {n} (95 % interval" in md
    assert "Rank among all models" not in md and "### Warning" not in md
    assert "| perovskites | " in md and " †" in md
    assert "### Missing predictions" in md and "Stated reason (`predictions.missing`)" in md


@pytest.mark.slow
def test_score_external_submission(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Zeta (coGN's predictions, external data) next to coGN alone: its cells are coGN's, it is
    ranked alone in its pool and tied with coGN among all models; the committed results hold more
    models, so they are reported stale."""
    others = tmp_path / "models"
    shutil.copytree(MODELS_DIR / "coGN", others / "coGN")
    td = {"external_data": True, "declaration": "pretrained on MPtrj"}
    zeta = _submit(tmp_path / "pr", training_data=td)
    out = tmp_path / "out"
    args = ["score", str(zeta), *SCORE_DIRS, "--models", str(others), "--out", str(out)]
    code, md = _run(args, capsys)
    assert code == 0
    report = json.loads((out / "Zeta.json").read_text())
    committed = json.loads((RESULTS / "leaderboard.json").read_text())

    def strip(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in r.items() if k != "model"} for r in rows]

    assert scoring.close(
        strip(report["results"]),
        strip([r for r in committed["results"] if r["model"] == "coGN"]),
    )
    assert report["model"]["external_data"] is True and report["n_pool"] == 1
    assert (report["model"]["rank"], report["model"]["rank_ci"]) == (1, [1, 1])
    assert report["overall_rank"]["rank"] == 1 and report["overall_rank"]["n_models"] == 2
    assert report["stale_results"] == ["metrics.csv", "bootstrap.csv"]
    assert "Rank by OOD nMAE among external-data models: 1 of 1" in md
    assert "- Rank among all models: 1 of 2" in md and "### Warning" in md
    assert "Every canonical val/test ID is predicted." in md


def test_load(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["load", "matbench_jdft2d", "index", "--source", str(ROOT), "--cache", str(tmp_path)]
    code, out = _run(args, capsys)
    assert code == 0
    assert out.splitlines()[0] == (
        f"train: 446 materials -> {tmp_path / 'v1.0' / 'jdft2d' / 'random' / 'train.csv'}"
    )
    assert out.splitlines()[-1] == loader.STRUCTURES_NOTE
    assert cli.main(["load", "jdft2d", "nosuchsplit", "--cache", str(tmp_path)]) == 1
    assert "unknown split label" in capsys.readouterr().err
