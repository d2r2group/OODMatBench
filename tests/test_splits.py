import csv
import gzip
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from oodmatbench import splitcsv, splits
from oodmatbench.catalog import DATASETS, DUPLICATE_TEST_SETS, SETS, SPLITS

SPLITS_DIR = Path(__file__).resolve().parents[1] / splits.DEFAULT_OUT

# Six materials; mat3 and mat4 have no neighbour within 5 Å in this fake dataset.
COMPS = ["Fe2O3", "NaCl", "Fe", "NaN", "SiO2", "NaCl"]
SETS_OF = {
    "random": ["train", "train", "val", "test", "train", "test"],
    "composition": ["train", "test", "train", "val", "train", "test"],
    "elements": ["test", "train", "test", "val", "train", "train"],
}
SETS_OF["chemsys"] = SETS_OF["composition"]


def _table(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Slim split table from `(mat_id, set, composition)` rows, in set order like `splitcsv`."""
    df = pd.DataFrame(rows, columns=["mat_id", "set", "composition"])
    df["set"] = pd.Categorical(df["set"], ["train", "val", "test"])
    df = df.sort_values("set", kind="stable").astype({"set": str})
    df["row"] = df.groupby("set").cumcount()
    df["y_true"] = 1.0
    return df[list(splitcsv.COLUMNS)].reset_index(drop=True)


def _write(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(df.to_csv(index=False).encode(), mtime=0))


def _sets(split: str) -> list[str]:
    return SETS_OF.get(split, SETS_OF["random"])


def _summary(split: str, raw: pd.DataFrame, labels: list[Any]) -> dict[str, Any]:
    n = raw["set"].value_counts()
    return {
        "create_train_validation_test_splits": {
            "split_type_validation": "index",
            "split_type_test": splits.MATFOLD_SPLIT[split],
            **splits.FRACTIONS,
        },
        "n_train": int(n.get("train", 0)),
        "n_validation": int(n.get("val", 0)),
        "n_test": int(n.get("test", 0)),
        "test_set_labels": labels,
    }


def _labels(split: str, raw: pd.DataFrame) -> list[Any]:
    test = raw[raw["set"] == "test"]
    if split == "random":
        return [splits.mat_number(m) for m in test["mat_id"]]
    if split == "composition":
        return sorted(set(test["composition"]))
    if split == "chemsys":
        chemsys = {"Fe2O3": "Fe-O", "NaCl": "Cl-Na", "Fe": "Fe", "NaN": "N-Na", "SiO2": "O-Si"}
        return sorted({chemsys[c] for c in test["composition"]})
    if split == "elements":
        return ["Fe", "O"]
    return ["P1"]  # symmetry labels: not recomputed


def _dataset(cache: Path, dataset: str, *, validated: bool) -> dict[str, dict[str, bytes]]:
    """Write a fake dataset's raw (and validated) tables; return its MatFold files per split."""
    matfold = {}
    for split in SPLITS:
        rows = [(f"mat{i}", s, c) for i, (s, c) in enumerate(zip(_sets(split), COMPS, strict=True))]
        raw = _table(rows)
        _write(splitcsv.cache_path(cache, dataset, split, validated=False), raw)
        if validated:
            canon = raw[~raw["mat_id"].isin({"mat3", "mat4"})].copy()
            canon.loc[canon["composition"] == "NaN", "composition"] = "Na1 N1"
            _write(splitcsv.cache_path(cache, dataset, split, validated=True), canon)
        matfold[split] = {
            "matfold.json": b'{"split_parameters": {"output_dir": "/home/x"}}',
            "matfold.summary.json": json.dumps(_summary(split, raw, _labels(split, raw))).encode(),
        }
    return matfold


@pytest.fixture
def known(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(splits.EMPTY_GRAPH, "mp_gap", frozenset({"mat3", "mat4"}))


def _setup(tmp_path: Path) -> tuple[Path, Path, dict[tuple[str, str], dict[str, bytes]]]:
    cache, out = tmp_path / "cache", tmp_path / "splits"
    for split, files in _dataset(cache, "jdft2d", validated=False).items():
        for name, data in files.items():
            (out / "jdft2d" / split).mkdir(parents=True, exist_ok=True)
            (out / "jdft2d" / split / name).write_bytes(data)
    archived = {("mp_gap", s): f for s, f in _dataset(cache, "mp_gap", validated=True).items()}
    return cache, out, archived


@pytest.mark.usefixtures("known")
def test_build(tmp_path: Path) -> None:
    cache, out, archived = _setup(tmp_path)
    files = splits.build(cache, out, archived, datasets=("jdft2d", "mp_gap"))

    def text(rel: str) -> str:
        return files[out / rel].decode()

    assert text("jdft2d/random/train_ids.txt") == "mat0\nmat1\nmat4\n"
    assert text("jdft2d/random/test_ids.txt") == "mat3\nmat5\n"
    assert text("mp_gap/random/test_ids.txt") == "mat5\n"  # mat3 dropped
    assert text("mp_gap/random/held_out_groups.txt") == "mat5\n"
    # composition labels are checked on the original `NaN` (sodium nitride), not `Na1 N1`
    assert text("mp_gap/composition/held_out_groups.txt") == "NaCl\n"
    assert text("mp_gap/elements/held_out_groups.txt") == "Fe\nO\n"
    assert text("mp_gap/sgnum/held_out_groups.txt") == "P1\n"
    assert files[out / "mp_gap/sgnum/matfold.json"] == b'{\n    "split_parameters": {}\n}\n'
    summary = archived[("mp_gap", "sgnum")]["matfold.summary.json"]
    assert files[out / "mp_gap/sgnum/matfold.summary.json"] == summary
    excluded = list(csv.DictReader(io.StringIO(text("excluded_ids.csv"))))
    assert [(r["dataset"], r["mat_id"], r["splits"]) for r in excluded] == [
        ("mp_gap", "mat3", "all"),
        ("mp_gap", "mat4", "all"),
    ]
    assert excluded[0]["reason"] == splits.REASONS["empty_graph"]
    assert len(files) == 2 * len(SPLITS) * 6 + 1


def test_build_rejects_unknown_drop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(splits.EMPTY_GRAPH, "mp_gap", frozenset({"mat3"}))
    cache, out, archived = _setup(tmp_path)
    with pytest.raises(ValueError, match=r"unknown \['mat4'\]"):
        splits.build(cache, out, archived, datasets=("mp_gap",))


@pytest.mark.usefixtures("known")
def test_build_split_specific_drop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(splits.ELEMENTS_ONLY, ("mp_gap", "elements"), frozenset({"mat1"}))
    cache, out, archived = _setup(tmp_path)
    path = splitcsv.cache_path(cache, "mp_gap", "elements", validated=True)
    df = splitcsv.read_table(path)
    _write(path, df[df["mat_id"] != "mat1"])
    files = splits.build(cache, out, archived, datasets=("mp_gap",))
    rows = list(csv.DictReader(io.StringIO(files[out / "excluded_ids.csv"].decode())))
    assert [(r["mat_id"], r["splits"]) for r in rows] == [
        ("mat1", "elements"),
        ("mat3", "all"),
        ("mat4", "all"),
    ]
    assert rows[0]["reason"] == splits.REASONS["elements_only"]


def test_build_requires_matfold_files(tmp_path: Path) -> None:
    cache, out, archived = _setup(tmp_path)
    (out / "jdft2d/chemsys/matfold.summary.json").unlink()
    with pytest.raises(ValueError, match="jdft2d/chemsys: MatFold files missing"):
        splits.build(cache, out, archived, datasets=("jdft2d",))


def test_build_rejects_summary_mismatch(tmp_path: Path) -> None:
    cache, out, archived = _setup(tmp_path)
    path = out / "jdft2d/sgnum/matfold.summary.json"
    summary = json.loads(path.read_text())
    summary["n_test"] += 1
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="n_test"):
        splits.build(cache, out, archived, datasets=("jdft2d",))


@pytest.mark.usefixtures("known")
def test_build_rejects_reordered_validated_split(tmp_path: Path) -> None:
    cache, out, archived = _setup(tmp_path)
    path = splitcsv.cache_path(cache, "mp_gap", "random", validated=True)
    df = splitcsv.read_table(path)
    _write(path, df.iloc[[1, 0, 2, 3]])
    with pytest.raises(ValueError, match="not the original minus some IDs"):
        splits.build(cache, out, archived, datasets=("mp_gap",))


def _groups(split: str, sets: list[str], comps: list[str], labels: list[Any]) -> list[str]:
    raw = _table([(f"mat{i}", s, c) for i, (s, c) in enumerate(zip(sets, comps, strict=True))])
    return splits.held_out_groups(_summary(split, raw, labels), raw, raw, split, "x")


def test_held_out_groups_checks() -> None:
    sets = ["train", "test", "test"]
    assert _groups("chemsys", sets, ["Fe", "Fe2O3", "OFe"], ["Fe-O"]) == ["Fe-O"]
    with pytest.raises(ValueError, match="without a test material"):
        _groups("composition", sets, ["Fe", "NaCl", "NaCl"], ["NaCl", "KCl"])
    with pytest.raises(ValueError, match=r"mat2 .* in no held-out group"):
        _groups("elements", sets, ["Fe", "NaCl", "KBr"], ["Na"])
    with pytest.raises(ValueError, match="row numbers"):
        _groups("random", sets, ["Fe", "Na", "K"], [1])
    with pytest.raises(ValueError, match="duplicate"):
        _groups("ptgroups", sets, ["Fe", "Na", "K"], ["group1", "group1"])


def test_archived_matfold(tmp_path: Path) -> None:
    path = tmp_path / "ood.tar.gz"
    members = {
        "./mp_gap/mf.index-val_periodictablegroups-test_0.7-0.1-0.2.json": b"a",
        "./mp_gap/mf.index-val_periodictablegroups-test_0.7-0.1-0.2.summary.json": b"b",
        "./mp_gap/mf.index-val_index-test_0.7-0.1-0.2.test.csv": b"mat_index\n",
    }
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    assert splits.archived_matfold(path) == {
        ("mp_gap", "ptgroups"): {"matfold.json": b"a", "matfold.summary.json": b"b"}
    }


def test_redact_matfold_json() -> None:
    data = json.dumps({"split_parameters": {"n_test_min": 10, "output_dir": "/home/x/splits"}})
    out = splits.redact_matfold_json(data.encode())
    assert out == b'{\n    "split_parameters": {\n        "n_test_min": 10\n    }\n}\n'
    assert splits.redact_matfold_json(out) == out


# Committed data/splits/: the exclusions and duplicate test set of data/splits/AUDIT.md.
def _committed(dataset: str, split: str, s: str) -> list[str]:
    return (SPLITS_DIR / dataset / split / f"{s}_ids.txt").read_text().split()


@pytest.mark.parametrize("dataset", DATASETS)
def test_committed_split_exclusions(dataset: str) -> None:
    full = {m for s in SETS for m in _committed(dataset, "random", s)}
    assert not full & splits.EMPTY_GRAPH.get(dataset, frozenset())
    with (SPLITS_DIR / "excluded_ids.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    assert {r["mat_id"] for r in rows if r["splits"] == "all"} == splits.EMPTY_GRAPH.get(
        dataset, frozenset()
    )
    for split in SPLITS:
        ids = [m for s in SETS for m in _committed(dataset, split, s)]
        assert len(ids) == len(set(ids))
        dropped = splits.ELEMENTS_ONLY.get((dataset, split), frozenset())
        assert set(ids) == full - dropped
        assert {r["mat_id"] for r in rows if r["splits"] == split} == dropped


@pytest.mark.parametrize("dataset", DATASETS)
def test_committed_duplicate_test_sets(dataset: str) -> None:
    first: dict[frozenset[str], str] = {}
    duplicates = {}
    for split in SPLITS:
        test = frozenset(_committed(dataset, split, "test"))
        if test in first:
            duplicates[(dataset, split)] = first[test]
        first.setdefault(test, split)
    assert duplicates == {k: v for k, v in DUPLICATE_TEST_SETS.items() if k[0] == dataset}
