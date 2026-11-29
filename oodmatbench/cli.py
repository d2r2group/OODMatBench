"""Command-line interface `oodmatbench`: the checks and scoring that CI runs on a submission.

- `oodmatbench validate models/<name>`: `metadata.yml` (schema v1 with the submission rules,
  `metadata.validate(..., submission=True)`; a `training_code` path must exist), then the
  prediction files (`predictions.validate`:
  columns, IDs, numbers, finite values) and the coverage rule (`submission.check_coverage`: a file
  per dataset and split, no train rows, only canonical IDs, the train-mean fallback within its
  limits, `predictions.missing: none` exactly when no ID is missing), and no other files under
  `predictions/`. Prints one line per problem; exit code 1 if there is any.
- `oodmatbench score models/<name>`: validates, then scores the model with every other model of
  `--models` exactly as `make results` would after adding it (all canonical IDs with the
  train-mean fallback, the same bootstrap resamples, `leaderboard.build`), without writing
  `results/`. Prints the PR comment (Markdown: aggregates with CIs, would-be rank within its pool
  and, for an external-data model, also among all models, per-split and per-cell results, missing
  IDs, fewer of them per set if the comment would exceed `MAX_COMMENT_CHARS`) and with
  `--out DIR` writes it to `DIR/<name>.md` and the same numbers to `DIR/<name>.json`
  (`score_report`). The model directory may lie outside `--models`; if
  `--models` has a model of the same name, the given directory replaces it. Warns if the other
  models' recomputed metrics differ from the committed `results/` (stale results).
- `oodmatbench load <dataset> <split>`: the split's train/val/test tables (IDs, targets, labels),
  cached in a user cache directory (`oodmatbench.loader`).

`--curated` applies the rules of the curated catalog models instead of the submission rules
(catalog name, maintainer-set `verified`, `training_code` null or anywhere in the repository), for
checking `models/` itself.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from oodmatbench import (
    catalog,
    leaderboard,
    loader,
    metadata,
    metrics,
    predictions,
    scoring,
    submission,
    targets,
)
from oodmatbench.catalog import DATASETS, SPLITS
from oodmatbench.splits import DEFAULT_OUT as DEFAULT_SPLITS

AGGREGATE_LABELS = {
    "ood_nmae": "OOD nMAE (headline, mean)",
    "random_nmae": "random-split nMAE (mean)",
    "degradation": "degradation ratio (geometric mean)",
    "ood_r2": "OOD R² (median)",
}

MAX_COMMENT_CHARS = 60_000  # GitHub's limit is 65 536 characters per comment
LISTED_IDS = (submission.LISTED_IDS, 10, 0)  # missing IDs listed per set, tried in turn


@dataclass
class Check:
    """Result of `check_model`: the parsed metadata (None if invalid), coverage and problems."""

    model: str
    meta: dict[str, Any] | None
    coverage: submission.Coverage
    problems: list[str] = field(default_factory=list)


def _missing_reason(model_dir: Path) -> str | None:
    """`predictions.missing` of a metadata file that failed validation, if it can be read."""
    try:
        raw = yaml.safe_load((model_dir / "metadata.yml").read_text())
        reason = raw["predictions"]["missing"]
    except (OSError, yaml.YAMLError, TypeError, KeyError):
        return None
    return reason if isinstance(reason, str) and reason.strip() else None


def _model_dir(path: Path) -> Path:
    """`path`, resolved if it has no name of its own (`.`, `..`)."""
    return path if path.name not in ("", ".", "..") else path.resolve()


def check_model(
    model_dir: Path, *, splits_dir: Path = DEFAULT_SPLITS, curated: bool = False
) -> Check:
    """Every rule `oodmatbench validate` checks (module docstring), all problems at once."""
    model_dir = _model_dir(model_dir)
    name = model_dir.name
    problems: list[str] = []
    meta: dict[str, Any] | None = None
    if not (model_dir / "metadata.yml").is_file():
        problems.append(f"metadata.yml: no file {model_dir / 'metadata.yml'}")
    else:
        try:
            meta = metadata.load(model_dir.parent, name, submission=not curated)
        except (ValueError, yaml.YAMLError) as e:
            problems.append(f"metadata.yml: {e}")
    if meta and meta["training_code"]:
        problems += _missing_code(model_dir, meta["training_code"]["location"])
    folder = model_dir / "predictions"
    if not folder.is_dir():
        problems.append(f"predictions: no directory {folder}")
        return Check(name, meta, submission.Coverage(name), problems)
    reason = meta["predictions"]["missing"] if meta else _missing_reason(model_dir)
    cov = submission.check_coverage(
        name, reason, models_dir=model_dir.parent, splits_dir=splits_dir
    )
    problems += [f"predictions: {p}" for p in cov.problems]
    expected = {
        predictions.prediction_path(model_dir.parent, name, d, s) for d in DATASETS for s in SPLITS
    }
    extra = sorted(p for p in folder.rglob("*") if p.is_file() and p not in expected)
    problems += [f"predictions: unexpected file {p.relative_to(model_dir)}" for p in extra]
    return Check(name, meta, cov, problems)


def _missing_code(model_dir: Path, location: str) -> list[str]:
    """The problem if `training_code.location`, a path (not a Zenodo DOI), does not exist: inside
    `models/<name>/` it is looked up in `model_dir` (which may lie outside `models/`), any other
    path relative to the repository root, `model_dir`'s grandparent (catalog models only)."""
    if re.fullmatch(metadata.ZENODO_PATTERN, location):
        return []
    own = f"models/{model_dir.name}/"
    path = (
        model_dir / location.removeprefix(own)
        if location.startswith(own)
        else model_dir.parent.parent / location
    )
    return [] if path.exists() else [f"metadata.yml: training_code.location {location} not found"]


def _csv_rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode())))


def _stale(results_dir: Path, recomputed: Mapping[str, bytes], skip: str) -> list[str]:
    """Committed result files whose rows of models other than `skip` differ from `recomputed`
    (beyond float noise, `scoring.close`)."""
    stale = []
    for name, data in recomputed.items():
        path = results_dir / name
        committed = _csv_rows(path.read_bytes()) if path.is_file() else []
        if not scoring.close([r for r in committed if r["model"] != skip], _csv_rows(data)):
            stale.append(name)
    return stale


def score_model(
    model_dir: Path,
    meta: Mapping[str, Any],
    *,
    models_dir: Path = scoring.DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    results_dir: Path = scoring.DEFAULT_OUT,
    schema: Path = leaderboard.DEFAULT_SCHEMA,
) -> dict[str, Any]:
    """The would-be leaderboard with `model_dir` (metadata `meta`, already validated) added to
    the models of `models_dir`, plus `overall_rank` (headline rank among all models, ignoring the
    external-data pools) and `stale` (committed `results/` files that disagree with the other
    models' recomputed rows). Nothing is written."""
    model_dir = _model_dir(model_dir)
    name = model_dir.name
    others = [m for m in scoring.discover_models(models_dir) if m != name]
    metas = {m: metadata.load(models_dir, m) for m in others} | {name: dict(meta)}
    inputs = {m: str(v["input"]) for m, v in metas.items()}
    order = catalog.model_order(inputs)
    pools = {m: bool(metas[m]["training_data"]["external_data"]) for m in order}
    mad = metrics.read_dataset_mad(results_dir / "dataset_mad.csv")
    kw: dict[str, Any] = {"splits_dir": splits_dir, "targets_dir": targets_dir, "mad": mad}
    rows, boot, samples = scoring.score_all(
        order, models_dir=models_dir, roots={name: model_dir.parent}, **kw
    )
    stale = (
        _stale(
            results_dir,
            {
                "metrics.csv": scoring.csv_bytes(
                    scoring.METRICS_COLUMNS, [r for r in rows if r["model"] != name]
                ),
                "bootstrap.csv": scoring.csv_bytes(
                    scoring.BOOTSTRAP_COLUMNS, [r for r in boot if r["model"] != name]
                ),
            },
            skip=name,
        )
        if others
        else []
    )
    estimates = scoring.cell_estimates(rows)
    agg = scoring.aggregate_rows(estimates, samples, order, inputs, pools)
    doc = leaderboard.build(
        leaderboard.read_csv(io.BytesIO(scoring.csv_bytes(scoring.METRICS_COLUMNS, rows))),
        leaderboard.read_csv(io.BytesIO(scoring.csv_bytes(scoring.BOOTSTRAP_COLUMNS, boot))),
        leaderboard.read_aggregates(io.BytesIO(scoring.csv_bytes(scoring.AGGREGATE_COLUMNS, agg))),
        pd.read_csv(results_dir / "dataset_mad.csv"),
        {m: metas[m] for m in order},
    )
    leaderboard.check_schema(doc, schema)
    overall = None
    if pools[name]:
        (r,) = (
            r
            for r in scoring.aggregate_rows(estimates, samples, order)
            if (r["scope"], r["group"], r["model"]) == ("rank", "", name)
        )
        overall = {
            "rank": int(r["estimate"]),  # type: ignore[call-overload]
            "rank_ci": [int(r["lo"]), int(r["hi"])],  # type: ignore[call-overload]
            "p_rank": float(r["p"]),  # type: ignore[arg-type]
            "n_models": len(order),
        }
    return {"leaderboard": doc, "overall_rank": overall, "stale": stale}


def score_report(model: str, scored: Mapping[str, Any], cov: submission.Coverage) -> dict[str, Any]:
    """The JSON report of `model`: its records of the would-be leaderboard (`score_model`), the
    size of its ranking pool, its rank among all models (external-data models only), its gaps and
    any stale result files."""
    doc = scored["leaderboard"]
    (record,) = (m for m in doc["models"] if m["name"] == model)
    pool = [m for m in doc["models"] if m["external_data"] == record["external_data"]]
    return {
        "benchmark_version": doc["benchmark_version"],
        "model": record,
        "n_pool": len(pool),
        "n_models": len(doc["models"]),
        "overall_rank": scored["overall_rank"],
        "by_split": [r for r in doc["by_split"] if r["model"] == model],
        "by_dataset": [r for r in doc["by_dataset"] if r["model"] == model],
        "differences": [d for d in doc["differences"] if model in (d["model"], d["vs"])],
        "results": [r for r in doc["results"] if r["model"] == model],
        "missing": [
            {
                "dataset": g.dataset,
                "split": g.split,
                "set": g.set,
                "n_canonical": g.n_canonical,
                "mat_ids": list(g.missing),
            }
            for g in cov.gaps
        ],
        "stale_results": list(scored["stale"]),
    }


def _fmt(x: float | None) -> str:
    """Three significant digits; `-` for None."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.3g}"


def _ci(ci: Sequence[float] | None) -> str:
    return f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else ""


def _rank(rec: Mapping[str, Any], n: int) -> str:
    lo, hi = rec["rank_ci"]
    share = f"{rec['p_rank'] * 100:.0f} % of resamples"
    return f"{rec['rank']} of {n} (95 % interval {lo} to {hi}, {share})"


def report_markdown(report: Mapping[str, Any], missing_section: str) -> str:
    """The PR comment of a `score_report`; `missing_section` is `submission.missing_markdown`."""
    m = report["model"]
    name = m["name"]
    pool = "external-data models" if m["external_data"] else "models without external data"
    lines = [
        f"## OODMatBench {report['benchmark_version']}: {name}",
        "",
        f"Input: {m['input']}. External training data: {'yes' if m['external_data'] else 'no'} "
        f"(ranked among {pool}). Scored on every canonical val/test ID with the models in this "
        "repository: these are the numbers and ranks the leaderboard would show after merging. "
        "CIs are 95 % test-sampling intervals (group bootstrap over the held-out groups).",
        "",
        "### Leaderboard",
        "",
        "| aggregate | estimate | 95 % CI |",
        "|---|---:|---|",
    ]
    lines += [
        f"| {label} | {_fmt(m[key])} | {_ci(m['ci'].get(key))} |"
        for key, label in AGGREGATE_LABELS.items()
    ]
    lines += ["", f"- Rank by OOD nMAE among {pool}: {_rank(m, report['n_pool'])}"]
    if report["overall_rank"] is not None:
        lines.append(
            f"- Rank among all models: {_rank(report['overall_rank'], report['n_models'])}"
        )
    lines += [
        "",
        "### Per split (test, mean over datasets)",
        "",
        "| split | nMAE | 95 % CI | R² (median) | degradation | rank |",
        "|---|---:|---|---:|---:|---:|",
    ]
    lines += [
        f"| {r['split']} | {_fmt(r['nmae'])} | {_ci(r['ci'].get('nmae'))} | {_fmt(r['r2'])} | "
        f"{_fmt(r['degradation'])} | {r['rank']} of {report['n_pool']} |"
        for r in report["by_split"]
    ]
    cells = {(r["dataset"], r["split"]): r for r in report["results"]}
    lines += [
        "",
        "### Test nMAE per dataset and split",
        "",
        "| dataset | " + " | ".join(SPLITS) + " |",
        "|---|" + "---:|" * len(SPLITS),
    ]
    for d in DATASETS:
        vals = []
        for s in SPLITS:
            r = cells[d, s]
            mark = " †" if r["duplicate_of"] else ""
            vals.append(_fmt(r["test"]["nmae"]) + mark)
        lines.append(f"| {d} | " + " | ".join(vals) + " |")
    dups = [r for r in report["results"] if r["duplicate_of"]]
    lines += [
        "",
        *(
            f"† {r['dataset']} {r['split']}: same test set as {r['duplicate_of']}, "
            "left out of every mean."
            for r in dups
        ),
        "",
        "<details><summary>All test and val metrics</summary>",
        "",
        "| dataset | split | test MAE | 95 % CI | RMSE | R² | nMAE | degradation | 95 % CI | "
        "val MAE | fallback IDs |",
        "|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    lines += [
        f"| {r['dataset']} | {r['split']} | {_fmt(t['mae'])} | {_ci(r['test_ci'].get('mae'))} | "
        f"{_fmt(t['rmse'])} | {_fmt(t['r2'])} | {_fmt(t['nmae'])} | {_fmt(t['degradation'])} | "
        f"{_ci(r['test_ci'].get('degradation'))} | {_fmt(r['val']['mae'])} | {r['n_fallback']} |"
        for r in report["results"]
        for t in [r["test"]]
    ]
    lines += ["", "</details>", "", missing_section.rstrip()]
    if report["stale_results"]:
        lines += [
            "",
            "### Warning",
            "",
            f"The committed {', '.join(report['stale_results'])} differ from the other models "
            "rescored here: `results/` is out of date (`make results`). The numbers above are "
            "from the rescoring.",
        ]
    return "\n".join(lines) + "\n"


def _json(value: Any) -> Any:
    """`value` with numpy scalars as Python ones (for `json.dumps`)."""
    if isinstance(value, dict):
        return {k: _json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _print_problems(check: Check) -> None:
    n = len(check.problems)
    print(f"{check.model}: {n} problem{'' if n == 1 else 's'}")
    for p in check.problems:
        print(f"- {p}")


def cmd_validate(args: argparse.Namespace) -> int:
    check = check_model(args.model_dir, splits_dir=args.splits, curated=args.curated)
    if check.problems:
        _print_problems(check)
        return 1
    cov = check.coverage
    gaps = (
        f"{cov.n_missing} canonical val/test IDs in {len(cov.gaps)} sets without a prediction "
        "(train-mean fallback)"
        if cov.gaps
        else "every canonical val/test ID predicted"
    )
    print(f"{check.model}: valid; {gaps}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    check = check_model(args.model_dir, splits_dir=args.splits, curated=args.curated)
    if check.problems:
        _print_problems(check)
        print("not scored: fix the problems above (`oodmatbench validate`)", file=sys.stderr)
        return 1
    assert check.meta is not None
    scored = score_model(
        args.model_dir,
        check.meta,
        models_dir=args.models,
        splits_dir=args.splits,
        targets_dir=args.targets,
        results_dir=args.results,
        schema=args.schema,
    )
    report = score_report(check.model, scored, check.coverage)
    reason = check.meta["predictions"]["missing"]
    comps = submission.compositions(args.targets)
    # GitHub rejects longer comments: list fewer missing IDs per set (the JSON has them all)
    for listed in LISTED_IDS:
        section = submission.missing_markdown(check.coverage, reason, comps, listed=listed)
        markdown = report_markdown(report, section)
        if len(markdown) <= MAX_COMMENT_CHARS:
            break
    print(markdown, end="")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{check.model}.md").write_text(markdown)
        text = json.dumps(_json(report), indent=1, allow_nan=False) + "\n"
        (args.out / f"{check.model}.json").write_text(text)
        print(f"wrote {args.out / check.model}.md and .json", file=sys.stderr)
    return 0


def cmd_load(args: argparse.Namespace) -> int:
    tables = loader.load(
        args.dataset, args.split, source=args.source, cache=args.cache, refresh=args.refresh
    )
    paths = loader.split_paths(
        catalog.canonical_dataset(args.dataset), catalog.canonical_split(args.split), args.cache
    )
    for s, table in tables.items():
        print(f"{s}: {len(table)} materials -> {paths[s]}")
    print(loader.STRUCTURES_NOTE)
    return 0


def parser() -> argparse.ArgumentParser:
    """The `oodmatbench` argument parser (subcommands `validate`, `score`, `load`)."""
    p = argparse.ArgumentParser(prog="oodmatbench", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    def model_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("model_dir", type=Path, help="the model's directory, models/<name>")
        sp.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
        sp.add_argument(
            "--curated",
            action="store_true",
            help="rules of the curated catalog models instead of the submission rules",
        )

    v = sub.add_parser("validate", help="check metadata, prediction files and coverage")
    model_args(v)
    v.set_defaults(func=cmd_validate)

    s = sub.add_parser("score", help="score against the other models, print the PR comment")
    model_args(s)
    s.add_argument("--models", type=Path, default=scoring.DEFAULT_MODELS)
    s.add_argument("--targets", type=Path, default=targets.DEFAULT_OUT)
    s.add_argument("--results", type=Path, default=scoring.DEFAULT_OUT)
    s.add_argument("--schema", type=Path, default=leaderboard.DEFAULT_SCHEMA)
    s.add_argument("--out", type=Path, help="also write <out>/<name>.md and <out>/<name>.json")
    s.set_defaults(func=cmd_score)

    ld = sub.add_parser("load", help="a split's train/val/test IDs and targets (cached)")
    ld.add_argument("dataset")
    ld.add_argument("split")
    ld.add_argument(
        "--source",
        default=loader.DEFAULT_SOURCE,
        help="benchmark repository checkout or raw-file base URL (default: current directory)",
    )
    ld.add_argument("--cache", type=Path, help="cache directory (default: the user cache)")
    ld.add_argument("--refresh", action="store_true", help="fetch again even if cached")
    ld.set_defaults(func=cmd_load)
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point of the `oodmatbench` console script; returns the exit code."""
    args = parser().parse_args(argv)
    try:
        code: int = args.func(args)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
