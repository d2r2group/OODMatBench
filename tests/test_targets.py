import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from oodmatbench import splitcsv, splits, targets
from oodmatbench.catalog import DATASETS, SPLITS

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / targets.DEFAULT_OUT
SPLITS_DIR = ROOT / splits.DEFAULT_OUT

# Fake dataset: mat4 and mat5 (both with Fe) are the test set of every split.
COMPS = ["NaCl", "SiO2", "MgO", "NaN", "Fe2O3", "FeS"]
SETS = ["train", "train", "val", "train", "test", "test"]
Y = [1.5, -2.25, 3.0, 0.125, 7.0, 8.5]
SYMMETRY = {  # (sgnum, pointgroup, crystalsys) per material
    "train": ("Fm-3m", "m-3m", "cubic"),
    "val": ("P2_1/c", "2/m", "monoclinic"),
    "test": ("R-3c", "-3m", "trigonal"),
}
ELEMENT_GROUPS = {"Na": 1, "Cl": 17, "Si": 14, "O": 16, "Mg": 2, "N": 15, "Fe": 8, "S": 16}


def _gz(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.encode(), mtime=0))


def _labels() -> pd.DataFrame:
    rows = []
    for i, (comp, s) in enumerate(zip(COMPS, SETS, strict=True)):
        els = targets.elements(comp).split()
        groups = sorted({f"group{ELEMENT_GROUPS[e]}" for e in els})
        chemsys = "-".join(els)
        rows.append((f"mat{i}", comp, chemsys, *SYMMETRY[s], " ".join(els), " ".join(groups)))
    return pd.DataFrame(rows, columns=list(targets.LABEL_COLUMNS))


def _summary(labels: pd.DataFrame, split: str) -> dict[str, Any]:
    test = [s == "test" for s in SETS]
    if split in targets.MULTI_LABEL:
        held = {"elements": ["Fe"], "ptgroups": ["group8"]}[split]
        own = [set(v.split()) for v in labels[split]]
        trainval = sorted(set().union(*own) - set(held))
    else:
        held = sorted({v for v, t in zip(labels[split], test, strict=True) if t})
        trainval = sorted({v for v, t in zip(labels[split], test, strict=True) if not t})
    return {
        "test_set_labels": held,
        "trainvalidation_set_labels": trainval,
        "naive_random_split_trainval_test": False,
    }


def _table(drop: frozenset[str] = frozenset(), nan_as: str = "NaN") -> pd.DataFrame:
    rows = [
        (f"mat{i}", s, y, nan_as if c == "NaN" else c)
        for i, (s, y, c) in enumerate(zip(SETS, Y, COMPS, strict=True))
        if f"mat{i}" not in drop
    ]
    df = pd.DataFrame(rows, columns=["mat_id", "set", "y_true", "composition"])
    df["set"] = pd.Categorical(df["set"], ["train", "val", "test"])
    df = df.sort_values("set", kind="stable").astype({"set": str})
    df["row"] = df.groupby("set").cumcount()
    return df[list(splitcsv.COLUMNS)].reset_index(drop=True)


def _matbench(path: Path, y: list[float], comps: list[str]) -> None:
    def structure(comp: str) -> dict[str, Any]:
        sites = [{"species": [{"element": e, "occu": 1}]} for e in targets.elements(comp).split()]
        return {"@class": "Structure", "sites": sites}

    data = {
        "index": list(range(len(y))),
        "columns": ["structure", "target"],
        "data": [[structure(c), v] for c, v in zip(comps, y, strict=True)],
    }
    _gz(path, json.dumps(data, indent=1))


def _setup(tmp_path: Path, dataset: str, *, validated: bool) -> dict[str, Path]:
    dirs = {k: tmp_path / k for k in ("cache", "labels", "matbench", "splits")}
    labels = _labels()
    _gz(dirs["labels"] / f"{dataset}.csv.gz", labels.to_csv(index=False))
    _matbench(dirs["matbench"] / f"{DATASETS[dataset].matbench_name}.json.gz", Y, COMPS)
    for split in SPLITS:
        _gz(
            splitcsv.cache_path(dirs["cache"], dataset, split, validated=False),
            _table().to_csv(index=False),
        )
        if validated:
            canon = _table(drop=frozenset({"mat1"}), nan_as="Na1 N1")
            _gz(
                splitcsv.cache_path(dirs["cache"], dataset, split, validated=True),
                canon.to_csv(index=False),
            )
        summary = dirs["splits"] / dataset / split / "matfold.summary.json"
        summary.parent.mkdir(parents=True, exist_ok=True)
        if split != "random":
            summary.write_text(json.dumps(_summary(labels, split)))
    return dirs


def _build(dirs: dict[str, Path], dataset: str) -> pd.DataFrame:
    return targets.build_dataset(
        dataset, dirs["cache"], dirs["labels"], dirs["matbench"], dirs["splits"]
    )


def test_matbench_id() -> None:
    assert targets.matbench_id("jdft2d", 0, 636) == "mb-jdft2d-001"
    assert targets.matbench_id("log_gvrh", 10986, 10987) == "mb-log-gvrh-10987"
    assert targets.matbench_id("mp_e_form", 0, 132752) == "mb-mp-e-form-000001"
    assert targets.matbench_id("phonons", 999, 1000) == "mb-phonons-1000"


def test_elements() -> None:
    assert targets.elements("Ca(AgGe)2") == "Ag Ca Ge"
    assert targets.elements("NaN") == "N Na"


def test_matbench_rows(tmp_path: Path) -> None:
    path = tmp_path / "mb.json.gz"
    _matbench(path, [1.0, 2.5], ["NaCl", "Fe2O3"])
    assert list(targets.matbench_rows(path)) == [(0, 1.0, "Cl Na"), (1, 2.5, "Fe O")]


def test_build(tmp_path: Path) -> None:
    dirs = _setup(tmp_path, "jdft2d", validated=False)
    out = _build(dirs, "jdft2d")
    assert tuple(out.columns) == targets.COLUMNS
    assert out["mat_id"].tolist() == [f"mat{i}" for i in range(6)]
    assert out["matbench_id"].tolist() == [f"mb-jdft2d-{i}" for i in range(1, 7)]
    assert out["y_true"].tolist() == Y
    assert out.iloc[4, 3:].to_list() == ["Fe2O3", "R-3c", "-3m", "trigonal", "Fe O"]
    path = tmp_path / "t.csv.gz"
    path.write_bytes(targets.to_bytes(out))
    pd.testing.assert_frame_equal(targets.read_targets(path), out)


def test_build_validated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(splits.EMPTY_GRAPH, "mp_gap", frozenset({"mat1"}))
    dirs = _setup(tmp_path, "mp_gap", validated=True)
    out = _build(dirs, "mp_gap")
    assert out["mat_id"].tolist() == ["mat0", "mat2", "mat3", "mat4", "mat5"]
    # Matbench numbering counts the dropped material; sodium nitride keeps its formula `NaN`.
    assert out["matbench_id"].tolist() == [f"mb-mp-gap-{i}" for i in (1, 3, 4, 5, 6)]
    assert out.loc[2, "composition"] == "NaN"
    assert out.loc[2, "elements"] == "N Na"


def test_matbench_mismatch(tmp_path: Path) -> None:
    dirs = _setup(tmp_path, "jdft2d", validated=False)
    path = dirs["matbench"] / "matbench_jdft2d.json.gz"
    _matbench(path, [*Y[:5], 9.0], COMPS)
    with pytest.raises(ValueError, match="target of mat5"):
        _build(dirs, "jdft2d")
    _matbench(path, Y, [*COMPS[:5], "FeSe"])
    with pytest.raises(ValueError, match="elements of mat5"):
        _build(dirs, "jdft2d")
    _matbench(path, Y[:5], COMPS[:5])
    with pytest.raises(ValueError, match="Matbench has 5 rows"):
        _build(dirs, "jdft2d")
    path.unlink()
    with pytest.raises(ValueError, match="make matbench"):
        _build(dirs, "jdft2d")


def test_label_mismatch(tmp_path: Path) -> None:
    dirs = _setup(tmp_path, "jdft2d", validated=False)
    labels = _labels()
    labels.loc[2, "sgnum"] = "R-3c"  # a val material in the held-out space group
    _gz(dirs["labels"] / "jdft2d.csv.gz", labels.to_csv(index=False))
    with pytest.raises(
        ValueError, match=r"jdft2d/sgnum: train/val material with labels \['R-3c'\]"
    ):
        _build(dirs, "jdft2d")
    labels = _labels()
    labels.loc[0, "composition"] = "Na2Cl2"
    _gz(dirs["labels"] / "jdft2d.csv.gz", labels.to_csv(index=False))
    with pytest.raises(ValueError, match="MatFold composition differs"):
        _build(dirs, "jdft2d")


def test_check_labels() -> None:
    labels = _labels().set_index("mat_id")
    raw = _table().set_index("mat_id").loc[labels.index].reset_index()
    for split in ("crystalsys", "elements", "ptgroups"):
        targets.check_labels(labels, raw, _summary(_labels(), split), f"x/{split}")
    summary = _summary(_labels(), "crystalsys")
    summary["test_set_labels"].append("hexagonal")
    with pytest.raises(ValueError, match="test labels differ"):
        targets.check_labels(labels, raw, summary, "x/crystalsys")
    summary = _summary(_labels(), "elements")
    summary["trainvalidation_set_labels"].remove("Mg")
    with pytest.raises(ValueError, match="in neither list"):
        targets.check_labels(labels, raw, summary, "x/elements")
    summary["naive_random_split_trainval_test"] = True  # Mg: an unlisted outlier
    targets.check_labels(labels, raw, summary, "x/elements")
    # An outlier sends a material to train even with a held-out label (MatFold's naive branch).
    summary["trainvalidation_set_labels"].remove("S")
    with pytest.raises(ValueError, match=r"test material with labels \['Fe', 'S'\]"):
        targets.check_labels(labels, raw, summary, "x/elements")
    summary = _summary(_labels(), "elements")
    summary["test_set_labels"] = ["S"]
    summary["trainvalidation_set_labels"] = ["Cl", "Fe", "Mg", "N", "Na", "O", "Si"]
    with pytest.raises(ValueError, match=r"test material with labels \['Fe', 'O'\]"):
        targets.check_labels(labels, raw, summary, "x/elements")


# Committed data/targets/: sizes of the canonical datasets (the random split's IDs), Matbench IDs,
# and agreement with data/splits/.
N_CANONICAL = {
    "jdft2d": 636,
    "phonons": 1265,
    "log_gvrh": 10983,
    "log_kvrh": 10983,
    "perovskites": 18928,
    "mp_gap": 106089,
    "mp_e_form": 132721,
}


@pytest.mark.parametrize("dataset", DATASETS)
def test_committed_targets(dataset: str) -> None:
    df = targets.read_targets(targets.target_path(TARGETS, dataset))
    assert tuple(df.columns) == targets.COLUMNS
    assert len(df) == N_CANONICAL[dataset]
    n = df["mat_id"].map(splits.mat_number)
    assert n.is_monotonic_increasing and n.is_unique
    prefix = DATASETS[dataset].matbench_name.replace("matbench", "mb").replace("_", "-")
    assert (df["matbench_id"].str.rsplit("-", n=1).str[0] == prefix).all()
    assert (df["matbench_id"].str.rsplit("-", n=1).str[1].astype(int) == n + 1).all()
    assert len(set(df["matbench_id"].str.len())) == 1
    assert (df[list(targets.COLUMNS)] != "").all().all()
    ids = set(df["mat_id"])
    for split in SPLITS:
        split_ids = set()
        for s in ("train", "val", "test"):
            split_ids |= set((SPLITS_DIR / dataset / split / f"{s}_ids.txt").read_text().split())
        assert split_ids <= ids
        assert split != "random" or split_ids == ids
    if dataset == "mp_e_form":
        assert set(df.loc[df["mat_id"].isin({"mat943", "mat13234"}), "composition"]) == {"NaN"}
