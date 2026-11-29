import io
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from oodmatbench import leaderboard, scoring
from oodmatbench.catalog import BENCHMARK_VERSION, DATASETS, DUPLICATE_TEST_SETS, SPLITS, aggregate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / scoring.DEFAULT_OUT
MODELS_DIR = ROOT / scoring.DEFAULT_MODELS
N_OOD = len(DATASETS) * (len(SPLITS) - 1) - len(DUPLICATE_TEST_SETS)


def _meta(external: bool = False) -> dict[str, Any]:
    return {
        "input": "structure",
        "n_params": None,
        "training_data": {"external_data": external},
        "verified": None,
    }


META = {m: _meta() for m in ("A", "B")}


def _metrics(seed: int = 0, models: Iterable[str] = tuple(META)) -> pd.DataFrame:
    """Synthetic metrics.csv over the full grid for `models` (default A and B)."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in DATASETS:
        for s in SPLITS:
            for set_ in ("val", "test"):
                for m in models:
                    row: dict[str, Any] = {"dataset": d, "split": s, "set": set_, "model": m}
                    row |= {k: rng.uniform(0.1, 1) for k in scoring.SCORE_METRICS}
                    row |= {"n_fallback": 0, "coverage": 1.0}
                    row["degradation"] = (
                        rng.uniform(1, 3) if set_ == "test" and s != "random" else np.nan
                    )
                    rows.append(row)
    return pd.DataFrame(rows)


def _boot(df: pd.DataFrame) -> pd.DataFrame:
    test = df[df["set"] == "test"]
    rows = [
        {
            "dataset": r.dataset,
            "split": r.split,
            "model": r.model,
            "metric": "mae",
            "lo": 0.0,
            "hi": 2.0,
        }
        for r in test.itertuples()
    ]
    return pd.DataFrame(rows)


def _mad() -> pd.DataFrame:
    return pd.DataFrame({"dataset": list(DATASETS), "n": 1, "mad": 1.0})


def _agg(
    df: pd.DataFrame, n_resamples: int = 50, pools: dict[str, bool] | None = None
) -> pd.DataFrame:
    """aggregate_bootstrap.csv of `df` with synthetic resamples: each cell's point estimate times
    noise that depends only on the cell's position (so perturbing one cell changes only its own)."""
    rng = np.random.default_rng(1)
    test = df[df["set"] == "test"]
    records: list[dict[str, Any]] = test.to_dict("records")  # type: ignore[assignment]
    estimates = {(r["dataset"], r["split"], r["model"]): r for r in records}
    samples = {
        key: {
            m: r[m] * rng.uniform(0.8, 1.2, n_resamples)
            for m in scoring.SPLIT_METRICS
            if not np.isnan(r[m])
        }
        for key, r in estimates.items()
    }
    models = list(dict.fromkeys(df["model"]))
    rows = scoring.aggregate_rows(estimates, samples, models, pools=pools)
    return leaderboard.read_aggregates(
        io.BytesIO(scoring.csv_bytes(scoring.AGGREGATE_COLUMNS, rows))
    )


def _build(
    df: pd.DataFrame,
    agg: pd.DataFrame | None = None,
    meta: dict[str, dict[str, Any]] = META,
) -> dict[str, Any]:
    pools = {m: v["training_data"]["external_data"] for m, v in meta.items()}
    agg = _agg(df, pools=pools) if agg is None else agg
    return leaderboard.build(df, _boot(df), agg, _mad(), meta)


def _aggregate_parts(doc: dict[str, Any]) -> list[Any]:
    return [doc["models"], doc["by_split"], doc["by_dataset"], doc["differences"]]


def test_no_aggregate_includes_duplicates() -> None:
    df = _metrics()
    base = _build(df)
    dup = (df["dataset"] == "perovskites") & (df["split"] == "pointgroup")
    df.loc[dup, ["nmae", "r2", "degradation"]] = 1e6
    changed = _build(df)
    assert _aggregate_parts(changed) == _aggregate_parts(base)
    # ... while the per-split rows keep the duplicate, marked
    rows = [r for r in changed["results"] if r["duplicate_of"]]
    assert {(r["dataset"], r["split"], r["duplicate_of"]) for r in rows} == {
        ("perovskites", "pointgroup", "sgnum")
    }
    assert all(r["test"]["nmae"] == 1e6 for r in rows)


def test_aggregates() -> None:
    df = _metrics()
    doc = _build(df)
    test = df[df["set"] == "test"]
    cells = test[[aggregate(d, s) for d, s in zip(test["dataset"], test["split"], strict=True)]]
    for p in doc["models"]:
        mine = cells[cells["model"] == p["name"]]
        assert p["n_ood"] == N_OOD == len(mine)
        assert p["ood_nmae"] == pytest.approx(mine["nmae"].mean(), rel=1e-12)
        geo = np.exp(np.log(mine["degradation"]).mean())
        assert p["degradation"] == pytest.approx(geo, rel=1e-12)
        assert p["ood_r2"] == pytest.approx(mine["r2"].median(), rel=1e-12)
        assert p["ood_nmae_median"] == pytest.approx(mine["nmae"].median(), rel=1e-12)
        rnd = test[(test["model"] == p["name"]) & (test["split"] == "random")]
        assert p["random_nmae"] == pytest.approx(rnd["nmae"].mean(), rel=1e-12)
    assert sorted(p["rank"] for p in doc["models"]) == [1, 2]
    best = min(doc["models"], key=lambda p: p["ood_nmae"])
    assert best["rank"] == 1
    best_median = min(doc["models"], key=lambda p: p["ood_nmae_median"])
    assert best_median["rank_median"] == 1
    assert sorted(p["rank_median"] for p in doc["models"]) == [1, 2]
    by_split = {(r["model"], r["split"]): r for r in doc["by_split"]}
    assert by_split["A", "pointgroup"]["n_datasets"] == len(DATASETS) - 1
    assert by_split["A", "sgnum"]["n_datasets"] == len(DATASETS)
    assert by_split["A", "random"]["degradation"] is None
    assert by_split["A", "random"]["n_datasets"] == len(DATASETS)
    sg = test[(test["model"] == "A") & (test["split"] == "sgnum")]
    assert by_split["A", "sgnum"]["r2"] == pytest.approx(sg["r2"].median(), rel=1e-12)
    by_dataset = {(r["model"], r["dataset"]): r for r in doc["by_dataset"]}
    assert by_dataset["A", "perovskites"]["n_splits"] == len(SPLITS) - 2
    assert by_dataset["A", "jdft2d"]["n_splits"] == len(SPLITS) - 1


def test_ties_share_rank() -> None:
    df = _metrics()
    df.loc[df["model"] == "B", "nmae"] = df.loc[df["model"] == "A", "nmae"].to_numpy()
    doc = _build(df)
    assert [p["rank"] for p in doc["models"]] == [1, 1]
    assert all(r["rank"] == 1 for r in doc["by_split"])


def test_external_data_models_ranked_apart() -> None:
    meta = {"A": _meta(), "B": _meta(), "X": _meta(external=True)}
    df = _metrics(models=meta)
    df.loc[df["model"] == "X", "nmae"] = 0.01  # best overall, but in its own pool
    doc = _build(df, meta=meta)
    by_name = {p["name"]: p for p in doc["models"]}
    assert sorted(by_name[m]["rank"] for m in "AB") == [1, 2]
    assert by_name["X"]["rank"] == 1 and by_name["X"]["rank_ci"] == [1, 1]
    assert by_name["X"]["rank_median"] == 1  # the median view is pooled as the headline
    assert [by_name[m]["external_data"] for m in "ABX"] == [False, False, True]
    assert max(by_name[m]["rank_ci"][1] for m in "AB") <= 2
    assert all(r["rank"] == 1 for r in doc["by_split"] if r["model"] == "X")
    assert len(doc["differences"]) == 3  # differences pair every model


def test_schema_and_version() -> None:
    doc = _build(_metrics())
    assert doc["benchmark_version"] == BENCHMARK_VERSION
    assert all(p["verified"] is False for p in doc["models"])
    leaderboard.check_schema(doc, ROOT / leaderboard.DEFAULT_SCHEMA)
    broken = {**doc, "models": [{**doc["models"][0], "rank": "1"}]}
    with pytest.raises(ValueError, match="models/0/rank"):
        leaderboard.check_schema(broken, ROOT / leaderboard.DEFAULT_SCHEMA)
    with pytest.raises(ValueError, match="benchmark_version"):
        leaderboard.check_schema(
            {k: v for k, v in doc.items() if k != "benchmark_version"},
            ROOT / leaderboard.DEFAULT_SCHEMA,
        )


def test_cis_attached() -> None:
    doc = _build(_metrics())
    for p in doc["models"]:
        assert set(p["ci"]) == {*scoring.SUMMARIES, scoring.MEDIAN_HEADLINE}
        assert 1 <= p["rank_ci"][0] <= p["rank_ci"][1] <= len(META)
        assert 0 <= p["p_rank"] <= 1
    for r in doc["by_split"]:
        want = {"nmae", "r2"} | ({"degradation"} if r["split"] != "random" else set())
        assert set(r["ci"]) == want
        assert "rank_ci" in r and "p_rank" in r
    assert all(set(r["ci"]) == set(scoring.SUMMARIES) for r in doc["by_dataset"])
    a, b = doc["models"]
    [diff] = doc["differences"]
    assert (diff["model"], diff["vs"]) == ("A", "B")
    assert diff["estimate"] == a["ood_nmae"] - b["ood_nmae"]
    assert diff["ci"][0] <= diff["ci"][1] and 0 <= diff["p"] <= 1


def test_stale_aggregates_rejected() -> None:
    df = _metrics()
    agg = _agg(df)
    stale = agg.copy()
    stale.loc[(stale["scope"] == "model") & (stale["metric"] == "ood_nmae"), "estimate"] += 0.01
    with pytest.raises(ValueError, match="estimate"):
        _build(df, stale)
    with pytest.raises(ValueError, match="no row"):
        _build(df, agg[agg["scope"] != "difference"])


@pytest.mark.parametrize("set_", ["val", "test"])
def test_incomplete_grid_rejected(set_: str) -> None:
    df = _metrics()
    with pytest.raises(ValueError, match="full grid"):
        _build(df.drop(df[(df["set"] == set_) & (df["model"] == "B")].index[:1]))
    with pytest.raises(ValueError, match="full grid"):
        _build(pd.concat([df, df.iloc[:1]]))


def test_dumps_is_json_without_nan() -> None:
    doc = _build(_metrics())
    assert json.loads(leaderboard.dumps(doc)) == doc
    with pytest.raises(ValueError):
        leaderboard.dumps({"x": [float("nan")]})


def test_result_rows_carry_cis_and_val() -> None:
    df = _metrics()
    row = _build(df)["results"][0]
    assert (row["dataset"], row["split"], row["model"]) == ("jdft2d", "random", "A")
    assert row["test_ci"] == {"mae": [0.0, 2.0]}
    want = df[(df["set"] == "val") & (df["model"] == "A")].iloc[0]
    assert row["val"]["mae"] == want["mae"]
    assert row["test"]["degradation"] is None
    test = df[df["set"] == "test"]
    worse = {
        (d, s, m): bool(mae > dummy)
        for d, s, m, mae, dummy in zip(
            test["dataset"],
            test["split"],
            test["model"],
            test["mae"],
            test["dummy_mae"],
            strict=True,
        )
    }
    for r in _build(df)["results"]:
        assert r["worse_than_dummy"] is worse[r["dataset"], r["split"], r["model"]]
    assert {r["worse_than_dummy"] for r in _build(df)["results"]} == {True, False}


def test_committed_leaderboard_is_current(tmp_path: Path) -> None:
    out = tmp_path / "leaderboard.json"
    leaderboard.write_leaderboard(
        results_dir=RESULTS,
        models_dir=MODELS_DIR,
        out=out,
        schema=ROOT / leaderboard.DEFAULT_SCHEMA,
    )
    assert out.read_bytes() == (RESULTS / "leaderboard.json").read_bytes()


def test_committed_leaderboard() -> None:
    doc = json.loads((RESULTS / "leaderboard.json").read_text())
    models = scoring.discover_models(MODELS_DIR)
    assert [p["name"] for p in doc["models"]] == models
    assert all(p["n_ood"] == N_OOD for p in doc["models"])
    assert len(doc["results"]) == len(DATASETS) * len(SPLITS) * len(models)
    # every test metric matches metrics.csv, every CI bootstrap.csv
    m = pd.read_csv(RESULTS / "metrics.csv", keep_default_na=False, na_values=[""])
    test = m[m["set"] == "test"].set_index(["dataset", "split", "model"])
    b = pd.read_csv(RESULTS / "bootstrap.csv").set_index(["dataset", "split", "model", "metric"])
    for r in doc["results"]:
        key = (r["dataset"], r["split"], r["model"])
        assert r["test"]["mae"] == test.loc[key, "mae"]
        assert r["test_ci"]["nmae"] == [b.loc[(*key, "nmae"), "lo"], b.loc[(*key, "nmae"), "hi"]]
        assert ("degradation" in r["test_ci"]) == (r["split"] != "random")
    # no aggregate is computed from perovskites pointgroup
    by_split = [r for r in doc["by_split"] if r["split"] == "pointgroup"]
    assert all(r["n_datasets"] == len(DATASETS) - 1 for r in by_split)
    n = len(models)
    assert len(doc["differences"]) == n * (n - 1) // 2
    for p in doc["models"]:
        lo, hi = p["ci"]["ood_nmae"]
        assert lo <= p["ood_nmae"] <= hi
    for p in doc["models"]:
        cells = test.loc[(slice(None), slice(None), p["name"]), :].reset_index()
        keep = [aggregate(d, s) for d, s in zip(cells["dataset"], cells["split"], strict=True)]
        assert p["ood_nmae"] == pytest.approx(cells.loc[keep, "nmae"].mean(), rel=1e-12)
