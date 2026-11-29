import csv
import io
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from oodmatbench import (
    bootstrap,
    catalog,
    metadata,
    metrics,
    palette,
    predictions,
    scoring,
    splits,
    targets,
)
from oodmatbench.catalog import DATASETS, DUPLICATE_TEST_SETS, SPLITS, aggregate
from oodmatbench.metadata import INPUTS

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / scoring.DEFAULT_MODELS
SPLITS_DIR = ROOT / splits.DEFAULT_OUT
TARGETS_DIR = ROOT / targets.DEFAULT_OUT
RESULTS = ROOT / scoring.DEFAULT_OUT
MODELS = scoring.discover_models(MODELS_DIR)


def _results(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name, keep_default_na=False, na_values=[""])


def _write_meta(models_dir: Path, name: str, input: str = "structure", **kw: object) -> None:
    """A valid metadata.yml for `name` in `models_dir`, from coGN's (`kw` replaces keys)."""
    meta = yaml.safe_load((MODELS_DIR / "coGN" / "metadata.yml").read_text())
    reference = catalog.MATBENCH_REFERENCES.get(name)
    meta |= {"name": name, "input": input, "matbench": {"reference": reference, "deviations": "-"}}
    (models_dir / name).mkdir(parents=True, exist_ok=True)
    (models_dir / name / "metadata.yml").write_text(yaml.safe_dump(meta | kw))


def test_discover_models(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no model"):
        scoring.discover_models(tmp_path)
    for name in ("coGN", "ALIGNN", "Zeta", "Alpha"):
        _write_meta(tmp_path, name)
    _write_meta(tmp_path, "CrabNet", "composition")
    _write_meta(tmp_path, "Omega", "composition")
    (tmp_path / "SchNet").mkdir()  # no metadata.yml: not ingested
    # catalog order, then the others by input type and name
    assert scoring.discover_models(tmp_path) == [
        "CrabNet", "coGN", "ALIGNN", "Omega", "Alpha", "Zeta"
    ]  # fmt: skip
    (tmp_path / "Bad").mkdir()
    (tmp_path / "Bad" / "metadata.yml").write_text("name: Bad\n")
    with pytest.raises(ValueError, match="Bad: missing keys"):
        scoring.discover_models(tmp_path)


def test_model_outside_the_catalog_scores(tmp_path: Path) -> None:
    """A submitted model (here AMMExpress's predictions under another name, using external data)
    is discovered, scored like the original and ranked in its own pool."""
    shutil.copytree(MODELS_DIR / "AMMExpress", tmp_path / "AMMExpress")
    shutil.copytree(MODELS_DIR / "AMMExpress" / "predictions", tmp_path / "Zeta" / "predictions")
    td = {"external_data": True, "declaration": "pretrained on MPtrj"}
    _write_meta(tmp_path, "Zeta", "composition", training_data=td)
    models = scoring.discover_models(tmp_path)
    assert models == ["AMMExpress", "Zeta"]
    assert scoring.external(tmp_path, models) == {"AMMExpress": False, "Zeta": True}
    rows, _, samples = scoring.score_all(
        models,
        models_dir=tmp_path,
        splits_dir=SPLITS_DIR,
        targets_dir=TARGETS_DIR,
        mad=metrics.read_dataset_mad(RESULTS / "dataset_mad.csv"),
        datasets=["jdft2d"],
        n_resamples=50,
    )
    by = {
        m: [{k: v for k, v in r.items() if k != "model"} for r in rows if r["model"] == m]
        for m in models
    }
    assert by["Zeta"] == by["AMMExpress"] and len(by["Zeta"]) == 2 * len(SPLITS)
    agg = scoring.aggregate_rows(
        scoring.cell_estimates(rows), samples, models, pools=scoring.external(tmp_path, models)
    )
    ranks = {r["model"]: r for r in agg if r["scope"] == "rank" and r["group"] == ""}
    assert ranks["AMMExpress"]["estimate"] == ranks["Zeta"]["estimate"] == 1
    assert palette.model_colors(models)["Zeta"] == palette.FALLBACK_MODEL_COLORS[0]


def test_committed_models() -> None:
    assert MODELS[0] == "CrabNet"
    assert set(MODELS) == {p.name for p in MODELS_DIR.iterdir() if p.is_dir()}


def _y_true(dataset: str) -> pd.Series:
    table = targets.read_targets(targets.target_path(TARGETS_DIR, dataset))
    return table.set_index("mat_id")["y_true"]


def test_missing_ids_get_the_train_mean() -> None:
    y = _y_true("jdft2d")
    data = scoring.load_split("jdft2d", "random", MODELS, y, models_dir=MODELS_DIR)
    assert data.train_mean == pytest.approx(y.loc[data.ids["train"]].mean())
    crab = data.preds["CrabNet"]["test"]
    missing = [m for m in data.ids["test"] if m not in crab.index]
    assert len(missing) == 1  # one single-element material
    filled = data.filled("CrabNet", "test")
    assert filled.index.tolist() == data.ids["test"]
    assert filled[missing[0]] == data.train_mean
    assert filled.drop(missing).equals(crab.reindex(filled.drop(missing).index))
    assert data.filled("coGN", "test").equals(data.preds["coGN"]["test"].reindex(data.ids["test"]))


def test_load_split_rejects_stray_ids_and_too_many_missing(tmp_path: Path) -> None:
    y = _y_true("jdft2d")
    folder = SPLITS_DIR / "jdft2d" / "random"
    val, test = ((folder / f"{s}_ids.txt").read_text().split() for s in ("val", "test"))
    df = pd.DataFrame({"mat_id": val + test, "set": ["val"] * len(val) + ["test"] * len(test)})
    df["y_pred"] = 1.0
    path = predictions.prediction_path(tmp_path, "coGN", "jdft2d", "random")
    predictions.write(df, path)
    assert scoring.load_split("jdft2d", "random", ["coGN"], y, models_dir=tmp_path).ids["val"]
    predictions.write(df.assign(set=["test"] * len(val) + ["val"] * len(test)), path)
    with pytest.raises(ValueError, match="not canonical val IDs"):
        scoring.load_split("jdft2d", "random", ["coGN"], y, models_dir=tmp_path)
    allowed = math.floor(predictions.MAX_FALLBACK * len(test))
    predictions.write(df.iloc[: len(val) + len(test) - allowed], path)
    scoring.load_split("jdft2d", "random", ["coGN"], y, models_dir=tmp_path)
    predictions.write(df.iloc[: len(val) + len(test) - allowed - 1], path)
    with pytest.raises(ValueError, match="train-mean fallback"):
        scoring.load_split("jdft2d", "random", ["coGN"], y, models_dir=tmp_path)
    predictions.write(df[df["set"] == "val"], path)
    with pytest.raises(ValueError, match="train-mean fallback"):
        scoring.load_split("jdft2d", "random", ["coGN"], y, models_dir=tmp_path)


def test_committed_results_match_jdft2d() -> None:
    # Full rescoring takes ≈30 s; jdft2d (all splits, all models, 1000 resamples) is quick.
    rows, boot, samples = scoring.score_all(
        MODELS,
        models_dir=MODELS_DIR,
        splits_dir=SPLITS_DIR,
        targets_dir=TARGETS_DIR,
        mad=metrics.read_dataset_mad(RESULTS / "dataset_mad.csv"),
        datasets=["jdft2d"],
    )
    for name, columns, got in (
        ("metrics.csv", scoring.METRICS_COLUMNS, rows),
        ("bootstrap.csv", scoring.BOOTSTRAP_COLUMNS, boot),
    ):
        committed = (RESULTS / name).read_text().splitlines()
        mine = scoring.csv_bytes(columns, got).decode().splitlines()
        assert committed[0] == mine[0]
        theirs = [r for r in committed if r.startswith("jdft2d,")]
        assert scoring.close(list(csv.reader(theirs)), list(csv.reader(mine[1:]))), name
    # per-dataset aggregates depend only on that dataset's cells
    agg = scoring.aggregate_rows(scoring.cell_estimates(rows), samples, MODELS)
    mine = scoring.csv_bytes(scoring.AGGREGATE_COLUMNS, agg).decode().splitlines()
    committed = (RESULTS / "aggregate_bootstrap.csv").read_text().splitlines()
    assert scoring.close(
        list(csv.reader(r for r in committed if r.startswith("dataset,jdft2d,"))),
        list(csv.reader(r for r in mine if r.startswith("dataset,"))),
    )


def test_metrics_table() -> None:
    m = _results("metrics.csv")
    grid = [(d, s, t, x) for d in DATASETS for s in SPLITS for t in ("val", "test") for x in MODELS]
    assert list(zip(m["dataset"], m["split"], m["set"], m["model"], strict=True)) == grid
    assert (m["source"] == "recomputed").all()
    assert ((m["coverage"] == 1) | (m["model"] == "CrabNet")).all()
    assert (m["n_fallback"] == m["n_canonical"] - m["n_predicted"]).all()
    assert ((m["n_fallback"] == 0) | (m["model"] == "CrabNet")).all()
    # exactly the models declaring `predictions.missing: none` (metadata.yml) have no fallback
    none = {
        x: metadata.load(MODELS_DIR, x)["predictions"]["missing"] == metadata.MISSING_NONE
        for x in MODELS
    }
    has_fallback = m.groupby("model")["n_fallback"].sum() > 0
    assert all(has_fallback[x] != none[x] for x in MODELS)
    assert (m["n_fallback"] <= predictions.MAX_FALLBACK * m["n_canonical"]).all()
    assert (m["n_fallback"] <= predictions.MAX_FALLBACK_N).all()
    test = m[m["set"] == "test"]
    random_mae = test[test["split"] == "random"].set_index(["dataset", "model"])["mae"]
    ood = test[test["split"] != "random"]
    expected = [random_mae[d, x] for d, x in zip(ood["dataset"], ood["model"], strict=True)]
    assert ood["degradation"].to_numpy() == pytest.approx(ood["mae"] / expected, rel=1e-12)
    assert test.loc[test["split"] == "random", "degradation"].isna().all()
    assert m.loc[m["set"] == "val", "degradation"].isna().all()


def test_bootstrap_table() -> None:
    b = _results("bootstrap.csv")
    assert ((b["lo"] <= b["estimate"]) & (b["estimate"] <= b["hi"])).all()
    per_split: dict[tuple[str, str, str], list[str]] = {}
    for d, s, x, metric in zip(b["dataset"], b["split"], b["model"], b["metric"], strict=True):
        per_split.setdefault((d, s, x), []).append(metric)
    assert len(per_split) == len(DATASETS) * len(SPLITS) * len(MODELS)
    for (_, split, _), got in per_split.items():
        want = scoring.BOOTSTRAP_METRICS
        assert tuple(got) == (want[:-1] if split == "random" else want)


def test_csv_cells() -> None:
    data = scoring.csv_bytes(("a", "b", "c"), [{"a": 0.1, "b": math.nan}, {"a": 3, "c": "x"}])
    assert list(csv.reader(io.StringIO(data.decode()))) == [
        ["a", "b", "c"],
        ["0.1", "", ""],
        ["3", "", "x"],
    ]


def _cells(
    seed: int = 0, n: int = 200
) -> tuple[dict[scoring.Cell, dict[str, object]], dict[scoring.Cell, dict[str, np.ndarray]]]:
    """Synthetic test estimates and resamples for models A and B on the full grid; B's nMAE is A's
    + 0.1 in every cell and resample."""
    rng = np.random.default_rng(seed)
    est: dict[scoring.Cell, dict[str, object]] = {}
    samp: dict[scoring.Cell, dict[str, np.ndarray]] = {}
    for d in DATASETS:
        for s in SPLITS:
            base = {m: rng.uniform(0.5, 2, n) for m in scoring.SPLIT_METRICS}
            if s == "random":
                del base["degradation"]
            for model, shift in (("A", 0.0), ("B", 0.1)):
                cell = {m: v + shift if m == "nmae" else v for m, v in base.items()}
                samp[d, s, model] = cell
                est[d, s, model] = {m: float(np.median(v)) for m, v in cell.items()} | {
                    "degradation": float(np.median(cell["degradation"])) if s != "random" else None
                }
    return est, samp


def _by_key(rows: list[scoring.Row]) -> dict[tuple[object, ...], scoring.Row]:
    return {
        tuple(r.get(c, "") for c in ("scope", "group", "model", "vs", "metric")): r for r in rows
    }


def test_aggregate_rows() -> None:
    est, samp = _cells()
    rows = _by_key(scoring.aggregate_rows(est, samp, ["A", "B"]))
    ood = [(d, s) for d in DATASETS for s in SPLITS if aggregate(d, s)]
    # headline: arithmetic mean over the aggregate cells, resample by resample
    head = np.mean([samp[d, s, "A"]["nmae"] for d, s in ood], axis=0)
    r = rows["model", "", "A", "", "ood_nmae"]
    assert (r["lo"], r["hi"]) == bootstrap.ci(head)
    assert r["estimate"] == pytest.approx(np.mean([est[d, s, "A"]["nmae"] for d, s in ood]))
    # degradation: geometric mean
    geo = np.exp(np.mean([np.log(samp[d, s, "A"]["degradation"]) for d, s in ood], axis=0))
    r = rows["model", "", "A", "", "degradation"]
    assert (r["lo"], r["hi"]) == pytest.approx(bootstrap.ci(geo), rel=1e-12)
    # R²: median (unbounded below), resample by resample
    med = np.median([samp[d, s, "A"]["r2"] for d, s in ood], axis=0)
    r = rows["model", "", "A", "", "ood_r2"]
    assert (r["lo"], r["hi"]) == bootstrap.ci(med)
    assert r["estimate"] == pytest.approx(np.median([est[d, s, "A"]["r2"] for d, s in ood]))
    # robustness view of the headline: the median nMAE over the same cells, model scope only
    med = np.median([samp[d, s, "A"]["nmae"] for d, s in ood], axis=0)
    r = rows["model", "", "A", "", scoring.MEDIAN_HEADLINE]
    assert (r["lo"], r["hi"]) == bootstrap.ci(med)
    assert r["estimate"] == pytest.approx(np.median([est[d, s, "A"]["nmae"] for d, s in ood]))
    assert not any(k[0] != "model" and k[4] == scoring.MEDIAN_HEADLINE for k in rows)
    # by split: over datasets; random has no degradation; the duplicate is left out
    r = rows["split", "pointgroup", "A", "", "nmae"]
    keep = [d for d in DATASETS if (d, "pointgroup") not in DUPLICATE_TEST_SETS]
    pg = np.mean([samp[d, "pointgroup", "A"]["nmae"] for d in keep], axis=0)
    assert (r["lo"], r["hi"]) == bootstrap.ci(pg)
    assert ("split", "random", "A", "", "degradation") not in rows
    # by dataset: random_nmae is that one cell's CI
    r = rows["dataset", "jdft2d", "A", "", "random_nmae"]
    assert (r["lo"], r["hi"]) == bootstrap.ci(samp["jdft2d", "random", "A"]["nmae"])
    # paired difference: B = A + 0.1 in every resample, so the CI collapses to -0.1
    r = rows["difference", "", "A", "B", "ood_nmae"]
    assert r["estimate"] == pytest.approx(-0.1)
    assert (r["lo"], r["hi"]) == pytest.approx((-0.1, -0.1))
    assert r["p"] == 0.0
    assert ("difference", "", "B", "A", "ood_nmae") not in rows
    # ranks: A beats B in every resample, on the headline and on every split
    for group, metric in [("", "ood_nmae"), *((s, "nmae") for s in SPLITS)]:
        a, b = rows["rank", group, "A", "", metric], rows["rank", group, "B", "", metric]
        assert (a["estimate"], a["lo"], a["hi"], a["p"]) == (1, 1, 1, 1.0)
        assert (b["estimate"], b["lo"], b["hi"], b["p"]) == (2, 2, 2, 1.0)


def test_aggregate_rows_by_input() -> None:
    est, samp = _cells()
    assert not any(r["scope"] == "input" for r in scoring.aggregate_rows(est, samp, ["A", "B"]))
    inputs = {"A": "composition", "B": "composition", "C": "structure"}
    for (d, s, m), cell in list(samp.items()):
        if m == "A":  # C degrades twice as much as A in every cell and resample
            samp[d, s, "C"] = cell | (
                {"degradation": 2 * cell["degradation"]} if "degradation" in cell else {}
            )
            est[d, s, "C"] = est[d, s, "A"] | (
                {"degradation": 2 * est[d, s, "A"]["degradation"]} if s != "random" else {}  # type: ignore[operator]
            )
    rows = _by_key(scoring.aggregate_rows(est, samp, ["A", "B", "C"], inputs))
    # composition pools A and B: geometric mean over both models' aggregate cells
    keys = [(d, "sgnum", m) for d in DATASETS for m in "AB" if aggregate(d, "sgnum")]
    geo = np.exp(np.mean([np.log(samp[k]["degradation"]) for k in keys], axis=0))
    r = rows["input", "sgnum", "composition", "", "degradation"]
    assert (r["lo"], r["hi"]) == pytest.approx(bootstrap.ci(geo), rel=1e-12)
    r = rows["input", "", "structure", "", "r2"]
    ood = [(d, s) for d in DATASETS for s in SPLITS if aggregate(d, s)]
    assert r["estimate"] == pytest.approx(np.median([est[d, s, "C"]["r2"] for d, s in ood]))
    # A and B share degradation resamples, so composition / structure = 1/2 in every resample
    for group in ["", *(s for s in SPLITS if s != "random")]:
        r = rows["input", group, "composition", "structure", scoring.INPUT_RATIO]
        assert r["estimate"] == pytest.approx(0.5)
        assert (r["lo"], r["hi"]) == pytest.approx((0.5, 0.5))
        assert r["p"] == 0.0
    assert ("input", "random", "composition", "", "degradation") not in rows
    one_type = scoring.aggregate_rows(est, samp, ["A", "B"], inputs)
    assert not any(r.get("metric") == scoring.INPUT_RATIO for r in one_type)


def test_aggregate_rows_skip_duplicates() -> None:
    est, samp = _cells()
    inputs = {"A": "composition", "B": "structure"}
    base = scoring.aggregate_rows(est, samp, ["A", "B"], inputs)
    for model in ("A", "B"):
        for key in DUPLICATE_TEST_SETS:
            samp[(*key, model)] = {m: v * 1e6 for m, v in samp[(*key, model)].items()}
            est[(*key, model)] = {m: v * 1e6 for m, v in est[(*key, model)].items()}  # type: ignore[operator]
    assert scoring.aggregate_rows(est, samp, ["A", "B"], inputs) == base


def test_rank_helpers() -> None:
    ranks = scoring._ranks(np.array([[0.3, 0.1], [0.1, 0.1], [0.3, 0.2]]))
    assert ranks.tolist() == [[2, 1], [1, 1], [2, 3]]
    assert scoring._rank_ci(np.array([1] * 30 + [2] * 960 + [3] * 10)) == (1, 2)


def test_kendall_tau() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert scoring._kendall_tau(x, x * 2) == 1.0
    assert scoring._kendall_tau(x, -x) == -1.0
    assert scoring._kendall_tau(x, np.array([1.0, 3.0, 2.0, 4.0])) == pytest.approx(4 / 6)
    # tau_b with ties in y (scipy.stats.kendalltau gives 2 / sqrt(6))
    tied = scoring._kendall_tau(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0]))
    assert tied == pytest.approx(2 / math.sqrt(6))
    assert np.isnan(scoring._kendall_tau(x, np.ones(4)))
    # columns are resamples
    cols = scoring._kendall_tau(np.stack([x, x], axis=1), np.stack([x, -x], axis=1))
    assert cols.tolist() == [1.0, -1.0]


def test_aggregate_rows_tau() -> None:
    est, samp = _cells()
    assert not any(r["scope"] == "tau" for r in scoring.aggregate_rows(est, samp, ["A", "B"]))
    flipped = "elements"  # C = A + 0.2 everywhere, except best of all on `elements`
    for (d, s, m), cell in list(samp.items()):
        if m == "A":
            shift = -0.2 if s == flipped else 0.2
            samp[d, s, "C"] = cell | {"nmae": cell["nmae"] + shift}
            est[d, s, "C"] = est[d, s, "A"] | {"nmae": est[d, s, "A"]["nmae"] + shift}  # type: ignore[operator]
    rows = _by_key(scoring.aggregate_rows(est, samp, ["A", "B", "C"]))
    taus = {k[1]: r for k, r in rows.items() if k[0] == "tau"}
    assert set(taus) == {"", *(s for s in SPLITS if s != "random")}
    for group, r in taus.items():
        assert (r["model"], r["vs"], r["metric"]) == ("", "random", scoring.TAU)
        want = -1 / 3 if group == flipped else 1.0  # C, A, B vs A, B, C: 1 of 3 pairs agrees
        assert r["estimate"] == pytest.approx(want)
        assert (r["lo"], r["hi"]) == pytest.approx((want, want))
        assert r["p"] == (1.0 if want <= 0 else 0.0)


def test_aggregate_table() -> None:
    a = _results("aggregate_bootstrap.csv")
    n, d, s = len(MODELS), len(DATASETS), len(SPLITS)
    counts = a["scope"].value_counts().to_dict()
    assert counts == {
        "model": 5 * n,  # SUMMARIES + MEDIAN_HEADLINE
        "split": n * (3 * s - 1),
        "dataset": 4 * n * d,
        "difference": n * (n - 1) // 2,
        "rank": n * (s + 1),
        "input": s * (len(INPUTS) * len(scoring.INPUT_METRICS) + 1),  # all OOD + each OOD split
        "tau": s,  # headline + each OOD split
    }
    assert (a["lo"] <= a["hi"]).all()
    rank = a[a["scope"] == "rank"]
    assert ((rank["lo"] >= 1) & (rank["hi"] <= n)).all()
