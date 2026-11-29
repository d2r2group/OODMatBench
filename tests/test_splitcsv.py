import io
import tarfile
from pathlib import Path

import pytest

from oodmatbench import splitcsv

STRUCT = "\"{'@module': 'pymatgen.core.structure', 'sites': [1, 2]}\""


def _csv(target: str, rows: list[tuple[str, str, str]]) -> bytes:
    lines = [f"mat_index,structure,{target},composition"]
    lines += [f"{m},{STRUCT},{y},{c}" for m, y, c in rows]
    return ("\n".join(lines) + "\n").encode()


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def _archive(tmp_path: Path, members: dict[str, bytes]) -> Path:
    path = tmp_path / "ood.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            _add(tar, name, data)
    return path


def _split(prefix: str, split: str, target: str, n0: int) -> dict[str, bytes]:
    stem = f"{prefix}mf.index-val_{split}-test_0.7-0.1-0.2"
    return {
        f"{stem}.train.csv": _csv(target, [(f"mat{n0}", "1.5", "Fe2O3"), ("mat9", "2", "Fe")]),
        f"{stem}.validation.csv": _csv(target, [(f"mat{n0 + 1}", "0.30000000000000004", "NaCl")]),
        f"{stem}.test.csv": _csv(target, [(f"mat{n0 + 2}", "-1e-05", "Si")]),
    }


def test_build_cache_and_read(tmp_path: Path) -> None:
    members = {
        **_split("./jdft2d/", "index", "exfoliation_en", 0),
        **_split("./gvrh/", "periodictablegroups", "log10(G_VRH)", 0),
        **_split("./gvrh/validated/", "periodictablegroups", "log10(G_VRH)", 3),
        "./gvrh/mf.index-val_periodictablegroups-test_0.7-0.1-0.2.json": b"{}",
    }
    cache = tmp_path / "cache"
    written = splitcsv.build_cache(_archive(tmp_path, members), cache)
    assert sorted(p.relative_to(cache).as_posix() for p in written) == [
        "jdft2d/random.csv.gz",
        "log_gvrh/ptgroups.csv.gz",
        "log_gvrh/ptgroups.validated.csv.gz",
    ]
    df = splitcsv.read_table(cache / "jdft2d/random.csv.gz")
    assert list(df.columns) == list(splitcsv.COLUMNS)
    assert df["mat_id"].tolist() == ["mat0", "mat9", "mat1", "mat2"]
    assert df["set"].tolist() == ["train", "train", "val", "test"]
    assert df["row"].tolist() == [0, 1, 0, 0]
    assert df["y_true"].tolist() == [1.5, 2.0, 0.30000000000000004, -1e-05]
    assert df["composition"].tolist() == ["Fe2O3", "Fe", "NaCl", "Si"]
    # log_gvrh is canonical in its validated variant, jdft2d in the top-level one
    canon = splitcsv.canonical_table(cache, "log_gvrh", "ptgroups")
    assert canon["mat_id"].iloc[0] == "mat3"
    assert splitcsv.canonical_table(cache, "jdft2d", "random")["mat_id"].iloc[0] == "mat0"


def test_build_cache_rejects_incomplete_split(tmp_path: Path) -> None:
    members = _split("jdft2d/", "index", "exfoliation_en", 0)
    del members["jdft2d/mf.index-val_index-test_0.7-0.1-0.2.test.csv"]
    with pytest.raises(ValueError, match="sets"):
        splitcsv.build_cache(_archive(tmp_path, members), tmp_path / "cache")


def test_build_cache_rejects_unexpected_header(tmp_path: Path) -> None:
    members = _split("jdft2d/", "index", "exfoliation_en", 0)
    members["jdft2d/mf.index-val_index-test_0.7-0.1-0.2.test.csv"] = b"mat_index,y\nmat1,2\n"
    with pytest.raises(ValueError, match="header"):
        splitcsv.build_cache(_archive(tmp_path, members), tmp_path / "cache")
