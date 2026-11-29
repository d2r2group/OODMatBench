import csv
import gzip
import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oodmatbench import ingest, predictions, splitcsv
from oodmatbench.catalog import DATASETS, SPLITS

# One tiny canonical split: (mat_id, set, y_true, composition); mat3 is unary (CrabNet drops it).
CANON = [
    ("mat0", "train", 1.0, "Fe2O3"),
    ("mat1", "train", 3.0, "NaCl"),
    ("mat3", "train", 5.0, "Si"),
    ("mat2", "val", 2.0, "MgO"),
    ("mat4", "val", 4.0, "GaAs"),
    ("mat5", "test", 6.0, "LiF"),
    ("mat6", "test", 0.5, "Cu"),
    ("mat7", "test", 9.0, "TiO2"),
]
PRED = {"mat0": 1.5, "mat1": 2.5, "mat3": 5.0, "mat2": 2.0, "mat4": 5.0, "mat5": 5.0, "mat6": 1.0}
PRED["mat7"] = 8.0
SET_NAMES = {"train": "train", "val": "val", "test": "test"}


def _write_cache(cache: Path, dataset: str, split: str) -> None:
    by_set: dict[str, list[tuple[str, str, str]]] = {"train": [], "val": [], "test": []}
    for mat_id, s, y, comp in CANON:
        by_set[s].append((mat_id, repr(y), comp))
    validated = dataset in splitcsv.VALIDATED
    splitcsv._write_table(splitcsv.cache_path(cache, dataset, split, validated=validated), by_set)


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    root = tmp_path / "cache"
    for d in DATASETS:
        for s in SPLITS:
            _write_cache(root, d, s)
    return root


def _rows(s: str) -> list[tuple[str, float, str]]:
    return [(m, y, c) for m, ss, y, c in CANON if ss == s]


def _preds_csv(s: str, *, n_atoms: bool = False) -> bytes:
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(["mat_index", *(["n_atoms"] if n_atoms else []), "y_true", "y_pred"])
    for m, y, _ in _rows(s):
        w.writerow([m, *([2] if n_atoms else []), np.float32(y), PRED[m]])
    return text.getvalue().encode()


def _metrics(s: str) -> dict[str, float]:
    rows = _rows(s)
    y = np.array([r[1] for r in rows])
    p = np.array([PRED[r[0]] for r in rows])
    return ingest.recompute(y, p)


def _members(model: str, ds_dir: str, split_dir: str) -> dict[str, bytes]:
    """Archive members of one run in `model`'s archive layout."""
    sets = ("train", "val", "test")
    if model in ("MEGNet", "SchNet", "CGCNN"):
        root = {
            "MEGNet": "results/megnet",
            "SchNet": "results/schnet_pbc",
            "CGCNN": "results/cgcnn",
        }
        d = f"{root[model]}/{ds_dir}/{split_dir}" + ("" if model == "MEGNet" else "/seed17")
        upper: dict[str, object] = {s: {k.upper(): v for k, v in _metrics(s).items()} for s in sets}
        reported = {"validation" if k == "val" else k: v for k, v in _metrics_all().items()}
        megnet: dict[str, object] = {"metrics": {}, "reported_final_metrics": reported}
        meta: dict[str, object] = megnet if model == "MEGNet" else upper
        if model == "SchNet":
            meta["elapsed_seconds"] = 12.5
        out = {f"{d}/preds_{s}.csv": _preds_csv(s, n_atoms=True) for s in sets}
        return {**out, f"{d}/metrics.json": json.dumps(meta).encode()}
    if model in ("coGN", "coNGN"):
        d = f"{ds_dir}__{split_dir}__{model}"
        meta = {"meta": {"train_time_s": 100.0}, **_metrics_all()}
        out = {f"{d}/predictions_{s}.csv": _preds_csv(s) for s in sets}
        return {**out, f"{d}/metrics.json": json.dumps(meta).encode()}
    if model == "AMMExpress":
        d = f"results/ammexpress/{ds_dir}/{split_dir}_validated/seed42"
        meta = {s: {**_metrics_all()[s], "n": 3} for s in sets} | {"elapsed_seconds": 3.3}
        out = {f"{d}/preds_{s}.csv": _preds_csv(s) for s in ("val", "test")}
        return {**out, f"{d}/metrics.json": json.dumps(meta).encode()}
    raise AssertionError(model)


def _metrics_all() -> dict[str, dict[str, float]]:
    return {s: _metrics(s) for s in ("train", "val", "test")}


def _crabnet_members(ds_dir: str, prefix: str) -> dict[str, bytes]:
    out = {}
    lines = ["split,r2,rmse"]
    for s in ("train", "val", "test"):
        rows = [r for r in _rows(s) if not ingest.is_unary(r[2])]
        text = "Index,composition,target,pred-0,uncertainty\n" + "".join(
            f"{i},{c},{np.float32(y)},{PRED[m]},0.25\n" for i, (m, y, c) in enumerate(rows)
        )
        out[f"crabnet/outputs/{ds_dir}/{prefix}_{s}_output.csv"] = text.encode()
        y = np.array([r[1] for r in rows])
        met = ingest.recompute(y, np.array([PRED[r[0]] for r in rows]))
        lines.append(f"{s},{met['r2']!r},{met['rmse']!r}")
    out[f"crabnet/outputs/{ds_dir}/{prefix}_metrics.csv"] = ("\n".join(lines) + "\n").encode()
    return out


@pytest.mark.parametrize("model", ["MEGNet", "SchNet", "CGCNN", "coGN", "coNGN", "AMMExpress"])
def test_readers(model: str, cache: Path) -> None:
    members = _members(model, "gvrh", "periodictablegroups")
    (run,) = ingest.SOURCES[model].read(members, cache)
    assert (run.model, run.dataset, run.split) == (model, "log_gvrh", "ptgroups")
    sets = ["val", "test"] if model == "AMMExpress" else ["train", "val", "test"]
    assert sorted(set(run.preds["set"])) == sorted(sets)
    assert run.archived["test"]["mae"] == pytest.approx(_metrics("test")["mae"])
    times = {"SchNet": 12.5, "coGN": 100.0, "coNGN": 100.0, "AMMExpress": 3.3}
    assert run.train_time_s == times.get(model)
    assert run.n_train == (3 if model == "AMMExpress" else None)
    chk = ingest.check(run, splitcsv.canonical_table(cache, run.dataset, run.split))
    assert chk.n == {"train": 3, "val": 2, "test": 3}
    assert chk.missing == {"train": 0, "val": 0, "test": 0}


def test_keep_filters_select_reader_inputs() -> None:
    assert ingest.SOURCES["SchNet"].keep("results/schnet_pbc/a/b/seed17/preds_val.csv")
    assert ingest.SOURCES["SchNet"].keep("results/schnet_pbc/a/b/seed17/metrics.json")
    assert not ingest.SOURCES["SchNet"].keep("results/schnet_pbc/a/b/seed17/history.csv")
    assert not ingest.SOURCES["CGCNN"].keep("results/cgcnn/a/b/seed17/best_model.pt")
    assert ingest.SOURCES["coGN"].keep("jdft2d__index__coGN/predictions_test.csv")
    assert not ingest.SOURCES["coGN"].keep("jdft2d__index__coNGN/predictions_test.csv")
    assert ingest.SOURCES["CrabNet"].keep("crabnet/outputs/gvrh/comp_val_output.csv")
    assert not ingest.SOURCES["CrabNet"].keep("crabnet/figures/loss_curve_data/gvrh/comp_lc.csv")


def test_crabnet_reader_aligns_by_order(cache: Path) -> None:
    (run,) = ingest.SOURCES["CrabNet"].read(_crabnet_members("kvrh", "comp"), cache)
    assert (run.dataset, run.split) == ("log_kvrh", "composition")
    # unary mat3 (Si) and mat6 (Cu) are skipped, the rest keep their canonical IDs
    assert run.preds["mat_id"].tolist() == ["mat0", "mat1", "mat2", "mat4", "mat5", "mat7"]
    assert run.preds["y_pred"].tolist() == [PRED[m] for m in run.preds["mat_id"]]
    assert (run.preds["y_std"] == 0.25).all()
    canon = splitcsv.canonical_table(cache, "log_kvrh", "composition")
    with pytest.raises(ValueError, match="canonical IDs missing"):
        ingest.check(run, canon)
    chk = ingest.check(run, canon, allow_missing=frozenset({"mat3", "mat6"}))
    assert chk.missing == {"train": 1, "val": 0, "test": 1}


def test_crabnet_ids_rejects_misaligned_rows() -> None:
    canon = pd.DataFrame(
        {
            "mat_id": ["mat0", "mat1"],
            "row": [0, 1],
            "y_true": [1.0, 2.0],
            "composition": ["NaCl", "MgO"],
        }
    )
    swapped = pd.DataFrame({"composition": ["MgO", "NaCl"], "target": [2.0, 1.0]})
    with pytest.raises(ValueError, match="row 0 does not match"):
        ingest._crabnet_ids(swapped, canon, "x")
    short = pd.DataFrame({"composition": ["NaCl"], "target": [1.0]})
    with pytest.raises(ValueError, match="1 CrabNet rows vs 2 non-unary"):
        ingest._crabnet_ids(short, canon, "x")


def test_is_unary() -> None:
    assert ingest.is_unary("Si")
    assert ingest.is_unary("O2")
    assert not ingest.is_unary("SiO2")
    assert not ingest.is_unary("Si0.5Ge0.5")


def test_targets_match_scales_with_largest_target() -> None:
    canon = np.array([0.0265, 1000.0])
    # float32 standardize round trip: 3e-6 absolute error on a small value is fine at this scale
    assert ingest.targets_match(np.array([0.026497, 1000.0001]), canon).all()
    assert not ingest.targets_match(np.array([0.0275, 1000.0]), canon)[0]


def test_recompute() -> None:
    m = ingest.recompute(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]))
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt(4 / 3))
    assert m["r2"] == pytest.approx(1 - 4 / 2)


def _run(**changes: object) -> ingest.Run:
    run, *_ = ingest.SOURCES["coGN"].read(_members("coGN", "jdft2d", "index"), Path())
    for k, v in changes.items():
        setattr(run, k, v)
    return run


def _canon(cache: Path) -> pd.DataFrame:
    return splitcsv.canonical_table(cache, "jdft2d", "random")


def test_check_rejects_unknown_and_missing_ids(cache: Path) -> None:
    run = _run()
    run.preds.loc[run.preds["mat_id"] == "mat7", "mat_id"] = "mat99"
    with pytest.raises(ValueError, match="1 IDs not in the canonical set, 1 canonical IDs missing"):
        ingest.check(run, _canon(cache))


def test_check_rejects_duplicates(cache: Path) -> None:
    run = _run()
    run.preds = pd.concat([run.preds, run.preds.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        ingest.check(run, _canon(cache))


def test_check_rejects_missing_test_set(cache: Path) -> None:
    run = _run()
    run.preds = run.preds[run.preds["set"] != "test"]
    with pytest.raises(ValueError, match="test: no predictions"):
        ingest.check(run, _canon(cache))


def test_check_rejects_wrong_targets(cache: Path) -> None:
    run = _run()
    run.preds["y_true"] = run.preds["y_true"] + np.where(run.preds.index == 0, 0.1, 0.0)
    with pytest.raises(ValueError, match="y_true differs"):
        ingest.check(run, _canon(cache))


def test_check_rejects_unreproduced_metrics(cache: Path) -> None:
    run = _run()
    run.archived["val"]["mae"] *= 1.01
    with pytest.raises(ValueError, match="recomputed mae"):
        ingest.check(run, _canon(cache))


def test_ingest_model_end_to_end(tmp_path: Path, cache: Path) -> None:
    members: dict[str, bytes] = {}
    for d in DATASETS:
        for s in SPLITS:
            split_dir = {"random": "index", "ptgroups": "periodictablegroups"}.get(s, s)
            members.update(_members("SchNet", {"log_gvrh": "gvrh"}.get(d, d), split_dir))
    models, staging = tmp_path / "models", tmp_path / "staging"
    results = ingest.ingest_model("SchNet", Path(), cache, models, staging, members=members)
    assert len(results) == len(DATASETS) * len(SPLITS)
    df = predictions.read(predictions.prediction_path(models, "SchNet", "mp_gap", "chemsys"))
    assert df["mat_id"].tolist() == ["mat2", "mat4", "mat5", "mat6", "mat7"]
    assert set(df["set"]) == {"val", "test"}
    train = predictions.read(predictions.prediction_path(staging, "SchNet", "mp_gap", "chemsys"))
    assert train["mat_id"].tolist() == ["mat0", "mat1", "mat3"]
    with (models / "SchNet" / "runs.csv").open() as f:
        runs = list(csv.DictReader(f))
    assert list(runs[0]) == list(ingest.RUNS_COLUMNS)
    assert [(r["dataset"], r["split"]) for r in runs[:2]] == [
        ("jdft2d", "random"),
        ("jdft2d", "composition"),
    ]
    assert runs[0]["train_time_s"] == "12.5"
    assert (runs[0]["n_train"], runs[0]["n_val"], runs[0]["n_test"]) == ("3", "2", "3")
    # train predictions are staged, so no archived train metrics in runs.csv
    assert runs[0]["train_mae"] == runs[0]["train_rmse"] == runs[0]["train_r2"] == ""

    del members["results/schnet_pbc/jdft2d/index/seed17/metrics.json"]
    with pytest.raises(ValueError, match="expected one run per"):
        ingest.ingest_model("SchNet", Path(), cache, models, staging, members=members)


def test_read_members_streams_selected_files(tmp_path: Path) -> None:
    path = tmp_path / "a.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in {"./keep/x.csv": b"1", "./drop/y.pt": b"2"}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    assert ingest.read_members(path, lambda n: n.startswith("keep/")) == {"keep/x.csv": b"1"}


def test_cache_table_is_gzip_csv(cache: Path) -> None:
    path = splitcsv.cache_path(cache, "jdft2d", "random", validated=False)
    assert gzip.decompress(path.read_bytes()).startswith(b"mat_id,set,row,y_true,composition\n")


def test_ingest_model_records_archived_train_metrics(tmp_path: Path, cache: Path) -> None:
    """A run without train predictions (AMMExpress) keeps its archived train metrics."""
    members: dict[str, bytes] = {}
    for d in DATASETS:
        for s in SPLITS:
            split_dir = {"random": "index", "ptgroups": "periodictablegroups"}.get(s, s)
            members.update(_members("AMMExpress", {"log_gvrh": "gvrh"}.get(d, d), split_dir))
    models, staging = tmp_path / "models", tmp_path / "staging"
    ingest.ingest_model("AMMExpress", Path(), cache, models, staging, members=members)
    assert not staging.exists()
    with (models / "AMMExpress" / "runs.csv").open() as f:
        runs = list(csv.DictReader(f))
    want = _metrics("train")
    for r in runs:
        assert {m: float(r[f"train_{m}"]) for m in ingest.TRAIN_METRICS} == want
