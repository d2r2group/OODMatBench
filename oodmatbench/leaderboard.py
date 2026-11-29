"""Leaderboard: `results/leaderboard.json` from `results/metrics.csv`, `results/bootstrap.csv`,
`results/aggregate_bootstrap.csv`, `results/dataset_mad.csv` and the models' `metadata.yml`.

Top-level keys:

- `schema_version` (`SCHEMA_VERSION`; stays 1 until the first release), `benchmark_version`
  (`catalog.BENCHMARK_VERSION`) and `headline` (the key of the headline aggregate);
- `datasets`: name, Matbench name, target, unit, MAD normalizer and its `n`;
- `splits`: name and whether it is OOD (every split except `random`);
- `duplicates`: the `catalog.DUPLICATE_TEST_SETS` (dataset, split, `duplicate_of`);
- `models`: name, input type, `n_params`, `external_data` (`metadata.yml` `training_data`),
  `verified` (whether a maintainer reproduced its predictions), `rank` (1 = lowest headline,
  among the models with the same `external_data`: external-data models are ranked apart) and the
  aggregates
  `ood_nmae` (**headline**: mean normalized test MAE over the aggregate cells), `random_nmae`
  (mean over datasets of the `random` split), `degradation` (geometric mean) and `ood_r2`
  (median) over the aggregate cells, `n_ood` (number of aggregate cells), plus `ci` (aggregate ->
  95 % test-sampling CI [lo, hi]), `rank_ci` (percentile interval of the resampled rank) and
  `p_rank` (fraction of resamples with the same rank), and the robustness view of the headline:
  `ood_nmae_median` (median nMAE over the aggregate cells, its CI in `ci`) and `rank_median` (its
  point rank, pooled as `rank`);
- `by_split`: per model and split, averages over datasets of `nmae`, `r2`, `degradation` (null for
  `random`), `n_datasets` (aggregate cells of the split; every dataset for `random`), `ci`, and
  `rank` / `rank_ci` / `p_rank` of `nmae` among the models of its pool on that split;
- `by_dataset`: per model and dataset, `ood_nmae`, `random_nmae`, `degradation`, `ood_r2`,
  `n_splits` (aggregate cells of the dataset) and `ci`;
- `differences`: per pair of models (in display order), the headline difference `model` - `vs`,
  its paired-bootstrap CI and `p` (fraction of resamples with `model` >= `vs`);
- `results`: one row per (dataset, split, model) with `duplicate_of` (null unless a duplicate),
  the test `n_fallback` (IDs given the train-mean fallback) and `coverage`, the `test` metrics
  (`mae, rmse, r2, nmae, dummy_mae, degradation`), `worse_than_dummy` (test MAE above that of the
  train-mean dummy), their 95 % test-sampling CIs `test_ci` (metric -> [lo, hi]) and the `val`
  metrics (`mae, rmse, r2, nmae`).

The **aggregate cells** are the OOD (dataset, split) pairs minus `DUPLICATE_TEST_SETS` (`aggregate`
says which cells feed a mean); duplicates stay in `results` only. Averages are over cells, each
weighted equally (`scoring.AGGREGATION`): geometric mean for the degradation ratio (so ratios 2
and 1/2 cancel), median for R² (unbounded below: one jdft2d cell far below 0 would dominate a
mean), arithmetic mean otherwise. The CIs, rank intervals and differences come from
`aggregate_bootstrap.csv` (`scoring.aggregate_rows`), whose estimates must match the averages
computed here (else `ValueError`: stale file). `metrics.csv` must have one val and one test row
per (dataset, split, model), else `ValueError` (`scoring` writes the full grid). Floats are
written with `repr`, NaN/undefined as null, one record per line so diffs stay readable. The
document is checked against `schemas/leaderboard.schema.json` (`check_schema`) before writing.

Usage: `python -m oodmatbench.leaderboard [--results DIR] [--models DIR] [--out FILE]
[--schema FILE]` (defaults `results`, `models`, `results/leaderboard.json`,
`schemas/leaderboard.schema.json`)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

import jsonschema
import pandas as pd

from oodmatbench import metadata
from oodmatbench.catalog import (
    BENCHMARK_VERSION,
    DATASETS,
    DUPLICATE_TEST_SETS,
    SPLITS,
    aggregate,
    is_ood,
)
from oodmatbench.scoring import (
    DEFAULT_MODELS,
    DEFAULT_OUT,
    HEADLINE,
    MEDIAN_HEADLINE,
    SPLIT_METRICS,
    SUMMARIES,
    average,
    write_if_changed,
)

DEFAULT_LEADERBOARD = DEFAULT_OUT / "leaderboard.json"
DEFAULT_SCHEMA = Path("schemas/leaderboard.schema.json")
SCHEMA_VERSION = 1
TEST_METRICS = ("mae", "rmse", "r2", "nmae", "dummy_mae", "degradation")
VAL_METRICS = ("mae", "rmse", "r2", "nmae")
CI_METRICS = ("mae", "rmse", "r2", "nmae", "degradation")


def _value(x: object) -> Any:
    """JSON value: None for missing/NaN, Python float/int/str otherwise."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    if hasattr(x, "item"):  # numpy scalar
        return _value(x.item())
    return x


def _average(values: Sequence[float], metric: str, how: str | None = None) -> float | None:
    """`scoring.average` of `metric` values, None for no values."""
    return average(values, metric, how) if values else None


def read_csv(source: Path | IO[bytes]) -> pd.DataFrame:
    """A results CSV with empty cells as NaN."""
    return pd.read_csv(source, keep_default_na=False, na_values=[""])


def read_aggregates(source: Path | IO[bytes]) -> pd.DataFrame:
    """`aggregate_bootstrap.csv` with empty cells as NaN, except empty strings in `group`, `vs`."""
    agg = read_csv(source)
    agg[["group", "vs"]] = agg[["group", "vs"]].astype(object).fillna("")
    return agg


def read_results(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`(metrics.csv, bootstrap.csv, aggregate_bootstrap.csv)` of `results_dir` (`read_aggregates`
    for the latter, empty cells as NaN otherwise)."""
    return (
        read_csv(results_dir / "metrics.csv"),
        read_csv(results_dir / "bootstrap.csv"),
        read_aggregates(results_dir / "aggregate_bootstrap.csv"),
    )


def _check_grid(metrics_df: pd.DataFrame, models: Sequence[str]) -> None:
    """`ValueError` unless `metrics_df` has exactly one val and one test row per (dataset, split,
    model)."""
    want = {(d, s, t, m) for d in DATASETS for s in SPLITS for t in ("val", "test") for m in models}
    cols = (metrics_df[c] for c in ("dataset", "split", "set", "model"))
    keys = list(zip(*cols, strict=True))
    if len(keys) != len(set(keys)) or set(keys) != want:
        missing = sorted(want - set(keys))[:5]
        raise ValueError(f"val/test rows are not the full grid; missing e.g. {missing}")


def result_rows(metrics_df: pd.DataFrame, boot: pd.DataFrame) -> list[dict[str, Any]]:
    """`results` records (see the module docstring), in `metrics.csv` test-row order."""

    def by_key(df: pd.DataFrame) -> dict[tuple[str, str, str], dict[Any, Any]]:
        return {(r["dataset"], r["split"], r["model"]): r for r in df.to_dict("records")}

    val = by_key(metrics_df[metrics_df["set"] == "val"])
    cis: dict[tuple[str, str, str], dict[str, list[Any]]] = {}
    for b in boot.to_dict("records"):
        key = (b["dataset"], b["split"], b["model"])
        cis.setdefault(key, {})[b["metric"]] = [_value(b["lo"]), _value(b["hi"])]
    rows = []
    for key, r in by_key(metrics_df[metrics_df["set"] == "test"]).items():
        v = val[key]
        rows.append(
            {
                "dataset": r["dataset"],
                "split": r["split"],
                "model": r["model"],
                "duplicate_of": DUPLICATE_TEST_SETS.get((r["dataset"], r["split"])),
                "n_fallback": _value(r["n_fallback"]),
                "coverage": _value(r["coverage"]),
                "test": {m: _value(r[m]) for m in TEST_METRICS},
                "worse_than_dummy": bool(r["mae"] > r["dummy_mae"]),
                "test_ci": {m: cis[key][m] for m in CI_METRICS if m in cis.get(key, {})},
                "val": {m: _value(v[m]) for m in VAL_METRICS},
            }
        )
    return rows


def _cells(rows: Iterable[Mapping[str, Any]], metric: str) -> list[float]:
    """Non-null test values of `metric` in `rows`."""
    return [r["test"][metric] for r in rows if r["test"][metric] is not None]


def aggregates(
    rows: Sequence[Mapping[str, Any]],
    models: Sequence[str],
    pools: Mapping[str, bool] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """`(per-model, by_split, by_dataset)` aggregates of the `results` records.

    Only aggregate cells (`aggregate`) enter a mean; per-model records are ranked by `ood_nmae`
    (`rank`) and by `ood_nmae_median` (`rank_median`), and by-split records by `nmae` within each
    split, each within its pool (`pools`: model -> uses external data; one pool if None; ties share
    the lower rank); per-model records carry no
    metadata yet and no record carries CIs yet (`attach_cis`).
    """
    pool = pools or {}
    agg = [r for r in rows if aggregate(r["dataset"], r["split"])]
    rnd = [r for r in rows if r["split"] == "random"]

    def summary(cells: list[Mapping[str, Any]], random: list[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            name: _average(_cells(random if kind == "random" else cells, metric), metric)
            for name, (kind, metric) in SUMMARIES.items()
        }

    per_model = []
    for m in models:
        cells = [r for r in agg if r["model"] == m]
        per_model.append({"name": m, **summary(cells, [r for r in rnd if r["model"] == m])})
        per_model[-1][MEDIAN_HEADLINE] = _average(_cells(cells, "nmae"), "nmae", "median")
        per_model[-1]["n_ood"] = len(cells)
    _rank(per_model, "ood_nmae", lambda r: pool.get(r["name"], False))
    _rank(per_model, MEDIAN_HEADLINE, lambda r: pool.get(r["name"], False), field="rank_median")

    by_split = []
    for m in models:
        for s in SPLITS:
            cells = [r for r in rows if r["model"] == m and r["split"] == s]
            cells = [r for r in cells if aggregate(r["dataset"], s) or s == "random"]
            by_split.append(
                {
                    "model": m,
                    "split": s,
                    **{m: _average(_cells(cells, m), m) for m in SPLIT_METRICS},
                    "n_datasets": len(cells),
                }
            )
    for s in SPLITS:
        split_rows = [r for r in by_split if r["split"] == s]
        _rank(split_rows, "nmae", lambda r: pool.get(r["model"], False))

    by_dataset = []
    for m in models:
        for d in DATASETS:
            cells = [r for r in agg if r["model"] == m and r["dataset"] == d]
            random = [r for r in rnd if r["model"] == m and r["dataset"] == d]
            by_dataset.append({"model": m, "dataset": d, **summary(cells, random)})
            by_dataset[-1]["n_splits"] = len(cells)
    return per_model, by_split, by_dataset


def _rank(
    records: Sequence[dict[str, Any]],
    key: str,
    pool: Callable[[Mapping[str, Any]], bool],
    field: str = "rank",
) -> None:
    """Set `field` of each record to its rank by `key` among the records of the same `pool` (1 =
    lowest; ties share the lower rank)."""
    for p in {pool(r) for r in records}:
        group = [r for r in records if pool(r) == p]
        scores = sorted(r[key] for r in group)
        for r in group:
            r[field] = scores.index(r[key]) + 1


def attach_cis(
    per_model: Sequence[dict[str, Any]],
    by_split: Sequence[dict[str, Any]],
    by_dataset: Sequence[dict[str, Any]],
    agg: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Add `ci` (and on per-model and by-split records `rank_ci`, `p_rank`) from the
    `aggregate_bootstrap.csv` rows `agg`; return the `differences` records.

    `ValueError` if a row is missing or its estimate differs from the record's value (stale file).
    """
    index = {
        (r["scope"], r["group"], r["model"], r["vs"], r["metric"]): r
        for r in agg.to_dict("records")
    }

    def row(scope: str, group: str, model: str, metric: str, value: Any, vs: str = "") -> Any:
        key = (scope, group, model, vs, metric)
        if key not in index:
            raise ValueError(f"aggregate_bootstrap.csv: no row {key}; rerun scoring")
        r = index[key]
        if not math.isclose(r["estimate"], value, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"aggregate_bootstrap.csv: {key} estimate {r['estimate']} != {value}")
        return r

    def cis(rec: dict[str, Any], model: str, scope: str, group: str, names: Iterable[str]) -> None:
        rec["ci"] = {}
        for name in names:
            if rec[name] is not None:
                r = row(scope, group, model, name, rec[name])
                rec["ci"][name] = [_value(r["lo"]), _value(r["hi"])]

    def rank(rec: dict[str, Any], model: str, group: str, metric: str) -> None:
        r = row("rank", group, model, metric, rec["rank"])
        rec["rank_ci"] = [int(r["lo"]), int(r["hi"])]
        rec["p_rank"] = _value(r["p"])

    for p in per_model:
        cis(p, p["name"], "model", "", [*SUMMARIES, MEDIAN_HEADLINE])
        rank(p, p["name"], "", HEADLINE)
    for r in by_split:
        cis(r, r["model"], "split", r["split"], SPLIT_METRICS)
        rank(r, r["model"], r["split"], "nmae")
    for r in by_dataset:
        cis(r, r["model"], "dataset", r["dataset"], SUMMARIES)

    headline = {p["name"]: p[HEADLINE] for p in per_model}
    differences = []
    names = list(headline)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            value = headline[a] - headline[b]
            r = row("difference", "", a, HEADLINE, value, vs=b)
            differences.append(
                {"model": a, "vs": b, "metric": HEADLINE, "estimate": value}
                | {"ci": [_value(r["lo"]), _value(r["hi"])], "p": _value(r["p"])}
            )
    return differences


def build(
    metrics_df: pd.DataFrame,
    boot: pd.DataFrame,
    agg: pd.DataFrame,
    mad: pd.DataFrame,
    meta: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """The leaderboard document. `meta` maps model -> parsed metadata.yml, in display order;
    `agg` is `aggregate_bootstrap.csv` as `read_results` returns it."""
    models = list(meta)
    _check_grid(metrics_df, models)
    rows = result_rows(metrics_df, boot)
    pools = {m: bool(meta[m]["training_data"]["external_data"]) for m in models}
    per_model, by_split, by_dataset = aggregates(rows, models, pools)
    differences = attach_cis(per_model, by_split, by_dataset, agg)
    mad_by = mad.set_index("dataset")
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "headline": "ood_nmae",
        "datasets": [
            {
                "name": d.name,
                "matbench_name": d.matbench_name,
                "target": d.target,
                "unit": d.unit,
                "mad": _value(mad_by.loc[d.name, "mad"]),
                "n": _value(mad_by.loc[d.name, "n"]),
            }
            for d in DATASETS.values()
        ],
        "splits": [{"name": s, "ood": is_ood(s)} for s in SPLITS],
        "duplicates": [
            {"dataset": d, "split": s, "duplicate_of": of}
            for (d, s), of in DUPLICATE_TEST_SETS.items()
        ],
        "models": [
            {
                "name": p["name"],
                "input": meta[p["name"]]["input"],
                "n_params": meta[p["name"]]["n_params"],
                "external_data": pools[p["name"]],
                "verified": meta[p["name"]]["verified"] is not None,
                **{k: v for k, v in p.items() if k != "name"},
            }
            for p in per_model
        ],
        "by_split": by_split,
        "by_dataset": by_dataset,
        "differences": differences,
        "results": rows,
    }


def dumps(doc: Mapping[str, Any]) -> bytes:
    """JSON text of `doc`: scalars inline, each list item on its own line (no NaN allowed)."""
    lines = ["{"]
    items = list(doc.items())
    for i, (key, value) in enumerate(items):
        sep = "," if i < len(items) - 1 else ""
        if isinstance(value, list):
            body = ",\n".join(f"    {json.dumps(x, allow_nan=False)}" for x in value)
            lines.append(f"  {json.dumps(key)}: [\n{body}\n  ]{sep}")
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value, allow_nan=False)}{sep}")
    lines.append("}")
    return ("\n".join(lines) + "\n").encode()


def check_schema(doc: Mapping[str, Any], schema: Path = DEFAULT_SCHEMA) -> None:
    """`ValueError` unless `doc` (as JSON) matches the JSON Schema in `schema`."""
    validator = jsonschema.Draft7Validator(json.loads(schema.read_text()))
    errors = sorted(validator.iter_errors(json.loads(dumps(doc))), key=lambda e: list(e.path))
    if errors:
        where = "/".join(map(str, errors[0].path))
        raise ValueError(
            f"leaderboard does not match {schema} ({len(errors)} errors): {where}: "
            f"{errors[0].message}"
        )


def write_leaderboard(
    *,
    results_dir: Path = DEFAULT_OUT,
    models_dir: Path = DEFAULT_MODELS,
    out: Path = DEFAULT_LEADERBOARD,
    schema: Path = DEFAULT_SCHEMA,
) -> Path:
    """Build the leaderboard from `results_dir` + `models_dir`, check it against `schema` and
    write it to `out` if changed.

    The models are those in `metrics.csv` (the ones `scoring` scored), in its order.
    """
    metrics_df, boot, agg = read_results(results_dir)
    mad = pd.read_csv(results_dir / "dataset_mad.csv")
    models = list(dict.fromkeys(metrics_df["model"]))
    meta = {m: metadata.load(models_dir, m) for m in models}
    doc = build(metrics_df, boot, agg, mad, meta)
    check_schema(doc, schema)
    return write_if_changed(out, dumps(doc))


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--out", type=Path, default=DEFAULT_LEADERBOARD)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    args = parser.parse_args(argv)
    path = write_leaderboard(
        results_dir=args.results, models_dir=args.models, out=args.out, schema=args.schema
    )
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
