"""Tests of `oodmatbench.submission`: the coverage rule and the missing-ID listing."""

import gzip
import shutil
from pathlib import Path

import pandas as pd
import pytest

from oodmatbench import metadata, predictions, scoring, splits, submission, targets

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / scoring.DEFAULT_MODELS
SPLITS_DIR = ROOT / splits.DEFAULT_OUT
TARGETS_DIR = ROOT / targets.DEFAULT_OUT
REASON = "Single-element compositions, which the featurizer cannot handle."


@pytest.fixture
def zeta(tmp_path: Path) -> Path:
    """`tmp_path/Zeta/predictions/`: a copy of coGN's (every canonical ID predicted)."""
    shutil.copytree(MODELS_DIR / "coGN" / "predictions", tmp_path / "Zeta" / "predictions")
    return tmp_path


def _check(models_dir: Path, reason: str = metadata.MISSING_NONE) -> submission.Coverage:
    return submission.check_coverage("Zeta", reason, models_dir=models_dir, splits_dir=SPLITS_DIR)


def _drop(models_dir: Path, dataset: str, split: str, set_: str, n: int) -> list[str]:
    """Remove the first `n` `set_` rows of Zeta's (dataset, split) file; return their IDs."""
    path = predictions.prediction_path(models_dir, "Zeta", dataset, split)
    df = predictions.read(path)
    rows = df.index[df["set"] == set_][:n]
    predictions.write(df.drop(rows), path)
    return [str(i) for i in df.loc[rows, "mat_id"]]


@pytest.mark.parametrize("model", scoring.discover_models(MODELS_DIR))
def test_committed_models_pass(model: str) -> None:
    reason = metadata.load(MODELS_DIR, model)["predictions"]["missing"]
    cov = submission.check_coverage(model, reason, models_dir=MODELS_DIR, splits_dir=SPLITS_DIR)
    assert cov.problems == []
    assert bool(cov.gaps) == (reason != metadata.MISSING_NONE)


def test_full_coverage(zeta: Path) -> None:
    cov = _check(zeta)
    assert cov.problems == [] and cov.gaps == [] and cov.n_missing == 0
    # a reason without missing IDs is a mistake too
    assert "set it to 'none'" in _check(zeta, REASON).problems[0]


def test_missing_ids_under_none_rejected(zeta: Path) -> None:
    dropped = _drop(zeta, "jdft2d", "random", "test", 1)
    cov = _check(zeta)
    assert [(g.dataset, g.split, g.set, g.missing) for g in cov.gaps] == [
        ("jdft2d", "random", "test", tuple(dropped))
    ]
    assert len(cov.problems) == 1 and "is 'none', but 1 canonical" in cov.problems[0]
    assert _check(zeta, REASON).problems == []  # a stated reason is accepted


def test_fallback_limits(zeta: Path) -> None:
    n_test = len((SPLITS_DIR / "jdft2d" / "random" / "test_ids.txt").read_text().split())
    _drop(zeta, "jdft2d", "random", "test", int(predictions.MAX_FALLBACK * n_test) + 1)
    cov = _check(zeta, REASON)
    assert len(cov.problems) == 1 and "fallback covers at most 5%" in cov.problems[0]


def test_missing_and_stray_files(zeta: Path) -> None:
    predictions.prediction_path(zeta, "Zeta", "phonons", "elements").unlink()
    path = predictions.prediction_path(zeta, "Zeta", "jdft2d", "chemsys")
    df = predictions.read(path)
    df.loc[df.index[df["set"] == "val"][0], "mat_id"] = "mat999999"
    predictions.write(df, path)
    problems = _check(zeta, REASON).problems
    assert any("phonons/elements: no prediction file" in p for p in problems)
    assert any("jdft2d/chemsys val: 1 IDs not in the canonical val set" in p for p in problems)
    bad = predictions.prediction_path(zeta, "Zeta", "jdft2d", "random")
    bad.write_bytes(gzip.compress(b"mat_id,set\nmat1,test\n"))
    assert any("jdft2d/random: random.csv.gz: columns" in p for p in _check(zeta).problems)
    bad.write_bytes(b"mat_id,set,y_pred\n")  # not gzip
    assert any("jdft2d/random: random.csv.gz: Not a gzipped" in p for p in _check(zeta).problems)


def test_missing_markdown(zeta: Path) -> None:
    dropped = _drop(zeta, "jdft2d", "random", "test", 3)
    _drop(zeta, "jdft2d", "sgnum", "val", 1)
    cov = _check(zeta, REASON)
    comps = submission.compositions(TARGETS_DIR)
    md = submission.missing_markdown(cov, REASON, comps, listed=2)
    assert "4 canonical val/test IDs in 2 sets" in md
    assert f"Stated reason (`predictions.missing`): {REASON}" in md
    assert "| jdft2d | random | test | 3 |" in md and "| jdft2d | sgnum | val | 1 |" in md
    first = dropped[0]
    assert f"`{first}` {comps['jdft2d'][first]}" in md
    assert "… and 1 more" in md and f"`{dropped[2]}`" not in md
    short = submission.missing_markdown(cov, REASON, comps, listed=0)
    assert "| jdft2d | random | test | 3 |" in short and "<details>" not in short
    assert "Every canonical val/test ID is predicted." in submission.missing_markdown(
        submission.Coverage("Zeta"), metadata.MISSING_NONE, comps
    )
    hostile = "ping @octocat <img src=x>\n## heading & more"
    md = submission.missing_markdown(cov, hostile, comps)
    assert "ping &#64;octocat &lt;img src=x&gt; ## heading &amp; more" in md
    assert "@" not in md and "<img" not in md


def test_compositions_keep_nan_formula() -> None:
    comps = submission.compositions(TARGETS_DIR)
    assert isinstance(comps["mp_e_form"], pd.Series)
    assert comps["mp_e_form"]["mat943"] == "NaN"  # sodium nitride, not a missing value


def test_train_rows_rejected(zeta: Path) -> None:
    path = predictions.prediction_path(zeta, "Zeta", "jdft2d", "random")
    df = predictions.read(path)
    train = (SPLITS_DIR / "jdft2d" / "random" / "train_ids.txt").read_text().splitlines()[:2]
    extra = pd.DataFrame({"mat_id": train, "set": "train", "y_pred": 1.0})
    predictions.write(pd.concat([df, extra], ignore_index=True), path)
    assert _check(zeta).problems == [
        "jdft2d/random: 2 train rows; leave train predictions out of the file (only val and "
        "test rows are submitted)"
    ]
