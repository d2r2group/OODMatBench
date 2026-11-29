"""Tests of `oodmatbench.loader`: split tables from the repository or a URL, and the cache."""

import io
from pathlib import Path

import pandas as pd
import pytest

from oodmatbench import loader, targets

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data" / "splits" / "jdft2d" / "sgnum"


def test_load_from_repository(tmp_path: Path) -> None:
    tables = loader.load("jdft2d", "sgnum", source=str(ROOT), cache=tmp_path)
    table = targets.read_targets(ROOT / "data" / "targets" / "jdft2d.csv.gz").set_index("mat_id")
    for s in ("train", "val", "test"):
        ids = (SPLIT / f"{s}_ids.txt").read_text().splitlines()
        got = tables[s]
        assert got.columns.tolist() == list(targets.COLUMNS)
        assert got["mat_id"].tolist() == ids
        pd.testing.assert_series_equal(
            got.set_index("mat_id")["y_true"], table.loc[ids, "y_true"], check_names=False
        )
    assert sorted(p.name for p in (tmp_path / "v1.0" / "jdft2d").iterdir()) == [
        "sgnum",
        "targets.csv.gz",
    ]


def test_cache_and_refresh(tmp_path: Path) -> None:
    first = loader.load("matbench_jdft2d", "Sgnum Split", source=str(ROOT), cache=tmp_path)
    # cached: the source is not read again
    again = loader.load("jdft2d", "sgnum", source=str(tmp_path / "nowhere"), cache=tmp_path)
    for s in first:
        pd.testing.assert_frame_equal(first[s], again[s])
    with pytest.raises(OSError):
        loader.load(
            "jdft2d", "sgnum", source=str(tmp_path / "nowhere"), cache=tmp_path, refresh=True
        )
    # a failed refresh keeps the cached tables
    pd.testing.assert_frame_equal(
        loader.load("jdft2d", "sgnum", cache=tmp_path)["test"], first["test"]
    )


def test_load_from_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        urls.append(url)
        return io.BytesIO((ROOT / url.removeprefix("https://example.org/repo/")).read_bytes())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    tables = loader.load("jdft2d", "sgnum", source="https://example.org/repo/", cache=tmp_path)
    assert len(tables["test"]) == len((SPLIT / "test_ids.txt").read_text().splitlines())
    assert urls == [
        "https://example.org/repo/data/targets/jdft2d.csv.gz",
        *(f"https://example.org/repo/data/splits/jdft2d/sgnum/{s}_ids.txt" for s in tables),
    ]


def test_unknown_names_and_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown dataset label"):
        loader.load("dielectrics", "random", cache=tmp_path)
    repo = tmp_path / "repo"
    (repo / "data" / "targets").mkdir(parents=True)
    (repo / "data" / "targets" / "jdft2d.csv.gz").write_bytes(
        (ROOT / "data" / "targets" / "jdft2d.csv.gz").read_bytes()
    )
    folder = repo / "data" / "splits" / "jdft2d" / "random"
    folder.mkdir(parents=True)
    for s in ("train", "val", "test"):
        (folder / f"{s}_ids.txt").write_text("mat0\nmat999999\n")
    with pytest.raises(ValueError, match=r"train: IDs without a target, e.g. \['mat999999'\]"):
        loader.load("jdft2d", "random", source=str(repo), cache=tmp_path / "cache")


def test_cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OODMATBENCH_CACHE", str(tmp_path / "a"))
    assert loader.cache_dir() == tmp_path / "a"
    monkeypatch.delenv("OODMATBENCH_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert loader.cache_dir() == tmp_path / "xdg" / "oodmatbench"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert loader.cache_dir().name == "oodmatbench"
