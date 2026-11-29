"""Site data export: the JSON files the SvelteKit site (`site/`) reads at build time, from
`results/` through `oodmatbench.views`, so the site shows the numbers the paper's figures plot.

Files in `--out` (default `site/src/lib/data/`), one JSON document each, NaN as null, floats at
full precision:

- `meta.json`: display orders (`models`, `datasets`, `splits`: `views` orders), colors (models:
  `palette.model_colors`, so submitted models get a fallback color), dataset markers and
  ratio-axis ticks (`oodmatbench.palette`), the duplicate splits with their note, the
  split texts (`SPLIT_INFO`: label, what MatFold holds out, group) with each OOD split's difficulty
  (geometric mean degradation over models) and the datasets its averages run over
  (`views.split_cells`), the split groups (`SPLIT_GROUPS`: label and why), the periodic-table
  layout (`oodmatbench.periodic`), the package and leaderboard schema versions, the benchmark
  version, the materials left out per dataset (`excluded`: dataset -> `all` = of every split,
  `split` = of single splits' sets, named in `splits`, from `data/splits/excluded_ids.csv`) and the
  few-group cells (`few_groups`, `views.few_group_cells`, at most `few_groups_max` held-out groups);
- `caveats.json` (`caveats`, read by the About page only): `retrain` (`views.retrain_gap`) with the
  medians of its ratio and CI half-width (`retrain_median`, `retrain_halfwidth_median`), `nested`
  (`views.nested_test_sets`) and `headline` (`views.headline_sensitivity`);
- `leaderboard.json`: `results/leaderboard.json` as is (layout in `oodmatbench.leaderboard`);
- `ranks.json`: `ranks` (`views.rank_table`) and `tau` (`views.tau_table`, column `group`);
- `input.json`: composition-only vs structure models (`views.input_table`);
- `val_test.json`: `runs` (`views.val_test_runs`) and `agreement` (`views.rank_agreement`);
- `diagnostics.json`: `cells` (`views.diagnostics_table`), `spearman` (column -> Spearman rho of
  the cells' degradation with it) and `split_stats` (`results/split_stats.csv`);
- `held_out.json`: `views.held_out_groups`, each split's largest `HELD_OUT_LISTED` groups as
  [label, n_test] pairs (`n_groups` counts them all);
- `overfit.json` (`views.overfit_runs`), `matbench.json` (`views.matbench_table`);
- `models.json`: per leaderboard model, its card (`MODEL_CARD_KEYS` of
  `models/<model>/metadata.yml`, `oodmatbench.metadata`) plus the summed `train_time_s` of its
  `runs.csv`, with `n_runs` and `n_runs_timed` (runs with a recorded time; total null if none;
  a submission has no `runs.csv`: 0 runs), `missing` (`predictions.missing`) and `fallback`
  (`fallback_summary`: test IDs given the train-mean fallback);
- `parity/<model>.json`: dataset -> split -> hexbin panel: `parity_extent.csv` fields (lo, hi,
  gridsize, n_test, n_outside), the extent's padding `pad` (`permaterial.PAD`: [lo, hi] is the
  target range widened by `pad` of it on each side), the lattice steps `sx`, `sy`
  (`permaterial.hex_steps`) and `bins` [col, row, count] (`parity_hexbin.csv`), centered at
  (lo + col · sx / 2, lo + row · sy / 2);
- `elements/<model>.json` and `elements/mean.json` (over every model, as in SI Fig. S8): dataset
  -> `random` (element -> nMAE, `views.random_map`) and `delta` (split -> element -> log2 ratio,
  `views.delta_map`); `mean.json` adds `held_out` (dataset -> split -> elements,
  `views.held_out_elements`).

JSON files in `--out` that the export no longer writes (e.g. a removed model's) are deleted. The
logo and favicon files (`LOGO_FILES` of `assets/logo/`) are copied to `--static`/logo
(default `site/static/logo/`), and the downloadable results (`DOWNLOAD_FILES` of `results/`) to
`--static`/downloads.

The parity points, which the site bins for its parity plots at their size and zoom, go to
`--static`/`parity-points/` (fetched by the page, not bundled). They are the only export not read
from `results/`: the test targets (`data/targets/`) and predictions (`models/`) as
`oodmatbench.permaterial` bins them, per leaderboard dataset and model:

- `index.json`: dataset -> split -> [offset, n_test], the split's slice of the files below;
- `<dataset>/true.f32`: every split's test targets in canonical test-ID order, splits
  concatenated in catalog order, little-endian float32;
- `<dataset>/<model>.f32`: the model's predictions of the same materials (fallback-filled as
  scored), same layout.

Files there that the export no longer writes are deleted too. Files are rewritten only if their
bytes change.

Usage: `python -m oodmatbench.sitedata [--results DIR] [--models DIR] [--splits DIR]
[--targets DIR] [--out DIR] [--static DIR] [--logo DIR]`
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oodmatbench import __version__, metadata, palette, periodic, targets, views
from oodmatbench.catalog import is_ood
from oodmatbench.permaterial import PAD, hex_steps, split_test_predictions
from oodmatbench.scoring import DEFAULT_MODELS, DEFAULT_OUT, write_if_changed
from oodmatbench.splits import DEFAULT_OUT as DEFAULT_SPLITS

DEFAULT_SITE_DATA = Path("site/src/lib/data")
DEFAULT_STATIC = Path("site/static")
DEFAULT_LOGO = Path("assets/logo")
POINTS_DIR = "parity-points"
DOWNLOADS_DIR = "downloads"
DOWNLOAD_FILES = ("leaderboard.json", "metrics.csv")  # of results/, linked from the About page
LOGO_FILES = (
    "logo.svg",
    "logo-dark.svg",
    "mark.svg",
    "mark-dark.svg",
    "favicon.svg",
    "favicon-32.png",
    "favicon-180.png",
    "favicon-512.png",
)
SITE_DATA_VERSION = 3  # bump on a breaking change of the files' layout
HELD_OUT_LISTED = 60
# metadata.yml keys shown on a model's page (the Matbench submission card, site/DESIGN.md §3)
MODEL_CARD_KEYS = (
    "name",
    "input",
    "submitted_by",
    "description",
    "model_code",
    "training_code",
    "paper",
    "license",
    "date",
    "training_data",
    "tuning",
    "config",
    "matbench",
    "n_params",
    "hardware",
    "verified",
)

# Site text per split: short label, what MatFold holds out from training, and its group on the
# landing page (`SPLIT_GROUPS`). `random` is the in-distribution reference.
SPLIT_INFO: dict[str, dict[str, str]] = {
    "random": {
        "label": "Random",
        "holds_out": "Nothing: a random 70/10/20 split, the in-distribution reference",
        "group": "reference",
    },
    "composition": {
        "label": "Composition",
        "holds_out": "Compositions (reduced formulas)",
        "group": "easy",
    },
    "chemsys": {"label": "Chemical system", "holds_out": "Chemical systems", "group": "easy"},
    "sgnum": {"label": "Space group", "holds_out": "Space groups", "group": "structural"},
    "pointgroup": {"label": "Point group", "holds_out": "Point groups", "group": "structural"},
    "crystalsys": {
        "label": "Crystal system",
        "holds_out": "Crystal systems",
        "group": "structural",
    },
    "elements": {
        "label": "Elements",
        "holds_out": "Elements: a test material contains a held-out element",
        "group": "element",
    },
    "ptgroups": {
        "label": "Periodic-table groups",
        "holds_out": "Periodic-table groups of the elements",
        "group": "element",
    },
}
# Split group -> (label, why its splits belong together).
SPLIT_GROUPS: dict[str, tuple[str, str]] = {
    "reference": ("in distribution", "the random split every degradation is measured against"),
    "easy": (
        "easy",
        "only identical compositions or chemical systems are held out, so chemically similar "
        "materials stay in training and the error barely rises",
    ),
    "structural": (
        "structural",
        "whole space groups, point groups or crystal systems are held out",
    ),
    "element": (
        "element",
        "materials with held-out elements or periodic-table groups form the test set, the hardest "
        "extrapolation",
    ),
}


def _value(x: Any) -> Any:
    """JSON value: None for missing/NaN, Python scalars for numpy ones, tuples as lists."""
    if x is None:
        return None
    if hasattr(x, "item") and not isinstance(x, (list, tuple, dict)):  # numpy scalar
        x = x.item()
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, (list, tuple)):
        return [_value(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _value(v) for k, v in x.items()}
    if x is pd.NA:
        return None
    return x


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows of `df` as JSON-ready dicts (`_value`)."""
    return [{str(k): _value(v) for k, v in r.items()} for r in df.to_dict("records")]


def series(s: pd.Series) -> dict[str, Any]:
    """`s` as a JSON-ready {index: value} dict, in index order."""
    return {str(k): _value(v) for k, v in s.items()}


def dumps(obj: Any) -> bytes:
    """Compact, reproducible JSON bytes (no NaN: missing values must be None already)."""
    return (
        json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()


def excluded(splits_dir: Path = DEFAULT_SPLITS) -> dict[str, dict[str, Any]]:
    """Dataset -> materials left out of every split (`all`) and of single splits' sets (`split`,
    those splits in `splits`), from `excluded_ids.csv`; datasets without any are absent."""
    ex = pd.read_csv(splits_dir / "excluded_ids.csv")
    out: dict[str, dict[str, Any]] = {}
    for d, g in ex.groupby("dataset", sort=False):
        some = g[g["splits"] != "all"]
        out[str(d)] = {"all": int((g["splits"] == "all").sum()), "split": len(some)}
        out[str(d)]["splits"] = sorted({s for v in some["splits"] for s in str(v).split(";")})
    return out


def meta(results: views.Results, splits_dir: Path = DEFAULT_SPLITS) -> dict[str, Any]:
    """`meta.json` (see the module docstring)."""
    lb = results.leaderboard
    splits = views.split_order(lb)
    unknown = [s for s in splits if s not in SPLIT_INFO]
    if unknown:
        raise ValueError(f"no SPLIT_INFO for {unknown}")
    difficulty = views.split_difficulty(lb)
    cells = views.split_cells(lb)
    return {
        "site_data_version": SITE_DATA_VERSION,
        "package_version": __version__,
        "leaderboard_schema_version": lb["schema_version"],
        "benchmark_version": lb["benchmark_version"],
        "headline": lb["headline"],
        "order": {
            "models": views.models(lb),
            "datasets": views.datasets(lb),
            "splits": splits,
        },
        "colors": {
            "models": palette.model_colors(views.models(lb)),
            "splits": palette.SPLIT_COLORS,
            "inputs": palette.INPUT_COLORS,
            "duplicate": palette.DUPLICATE_COLOR,
        },
        "markers": palette.DATASET_MARKERS,
        "ratio_ticks": palette.RATIO_TICKS,
        "duplicate_mark": palette.DUPLICATE_MARK,
        "duplicates": [
            {**d, "note": palette.duplicate_note(d["dataset"], d["split"], d["duplicate_of"])}
            for d in lb["duplicates"]
        ],
        "splits": [
            {"name": s, **SPLIT_INFO[s], "difficulty": difficulty.get(s) if is_ood(s) else None}
            | {"datasets": cells[s]}
            for s in splits
        ],
        "split_groups": [
            {"name": k, "label": label, "note": note} for k, (label, note) in SPLIT_GROUPS.items()
        ],
        "excluded": excluded(splits_dir),
        "few_groups_max": views.FEW_GROUPS,
        "few_groups": views.few_group_cells(results),
        "periodic": {
            "positions": {el: list(rc) for el, rc in periodic.POSITIONS.items()},
            "n_rows": periodic.N_ROWS,
            "n_cols": periodic.N_COLS,
            "f_row": periodic.F_ROW,
            "f_gap": periodic.F_GAP,
        },
    }


def caveats(results: views.Results, splits_dir: Path = DEFAULT_SPLITS) -> dict[str, Any]:
    """`caveats.json` (see the module docstring)."""
    lb = results.leaderboard
    retrain = views.retrain_gap(lb)
    return {
        "retrain": retrain,
        "retrain_median": statistics.median(r["ratio"] for r in retrain) if retrain else None,
        "retrain_halfwidth_median": (
            statistics.median(r["halfwidth"] for r in retrain) if retrain else None
        ),
        "nested": views.nested_test_sets(lb, splits_dir),
        "headline": views.headline_sensitivity(lb),
    }


def parity(results: views.Results, model: str) -> dict[str, Any]:
    """`parity/<model>.json`: dataset -> split -> panel."""
    lb = results.leaderboard
    ext = results.csv("parity_extent")
    extents = {(r["dataset"], r["split"]): r for r in ext[ext["model"] == model].to_dict("records")}
    hb = results.csv("parity_hexbin")
    bins = {k: g for k, g in hb[hb["model"] == model].groupby(["dataset", "split"], sort=False)}
    out: dict[str, Any] = {}
    for d in views.datasets(lb):
        for s in views.split_order(lb):
            if (d, s) not in extents:
                continue
            e = extents[d, s]
            sx, sy = hex_steps(float(e["lo"]), float(e["hi"]), int(e["gridsize"]))
            b = bins.get((d, s), hb.iloc[:0])
            out.setdefault(d, {})[s] = {
                **{k: _value(e[k]) for k in ("lo", "hi", "gridsize", "n_test", "n_outside")},
                "pad": PAD,
                "sx": sx,
                "sy": sy,
                "bins": b[["col", "row", "count"]].to_numpy().tolist(),
            }
    return out


def _f32(parts: list[Any]) -> bytes:
    """`parts` concatenated as little-endian float32 bytes."""
    return np.concatenate(parts).astype("<f4").tobytes()


def parity_points(
    results: views.Results,
    models_dir: Path = DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
) -> dict[str, bytes]:
    """The `parity-points/` files (module docstring), keyed by path relative to it."""
    lb = results.leaderboard
    models = views.models(lb)
    files: dict[str, bytes] = {}
    index: dict[str, dict[str, list[int]]] = {}
    for d in views.datasets(lb):
        y = targets.read_targets(targets.target_path(targets_dir, d)).set_index("mat_id")["y_true"]
        tests = split_test_predictions(d, models, y, models_dir=models_dir, splits_dir=splits_dir)
        offset = 0
        index[d] = {}
        for split, ids, _ in tests:
            index[d][split] = [offset, len(ids)]
            offset += len(ids)
        files[f"{d}/true.f32"] = _f32([y.loc[ids].to_numpy(dtype=float) for _, ids, _ in tests])
        for m in models:
            files[f"{d}/{m}.f32"] = _f32([preds[m] for _, _, preds in tests])
    files["index.json"] = dumps(index)
    return files


def element_maps(results: views.Results, model: str | None) -> dict[str, Any]:
    """`elements/<model>.json` (`model`), or `elements/mean.json` (None: every model)."""
    lb = results.leaderboard
    ood = [s for s in views.split_order(lb) if is_ood(s)]
    out: dict[str, Any] = {}
    for d in views.datasets(lb):
        table = views.element_table(results, d)
        if model is not None:
            table = table[table["model"] == model]
        if table.empty:
            continue
        out[d] = {
            "random": series(views.random_map(table)),
            "delta": {s: series(views.delta_map(table, s)) for s in ood},
        }
        if model is None:
            held = {s: sorted(views.held_out_elements(results, d, s)) for s in ood}
            out[d]["held_out"] = {s: els for s, els in held.items() if els}
    return out


def model_cards(results: views.Results, models_dir: Path = DEFAULT_MODELS) -> list[dict[str, Any]]:
    """`models.json`: the card of every leaderboard model, in display order."""
    cells = pd.DataFrame(results.leaderboard["results"])
    cards = []
    for m in views.models(results.leaderboard):
        meta = metadata.load(models_dir, m)
        runs_csv = models_dir / m / "runs.csv"  # written by ingestion; a submission has none
        runs = pd.read_csv(runs_csv) if runs_csv.is_file() else pd.DataFrame({"train_time_s": []})
        times = runs["train_time_s"].dropna()
        cards.append(
            {
                **{k: _value(meta[k]) for k in MODEL_CARD_KEYS},
                "train_time_s": float(times.sum()) if len(times) else None,
                "n_runs": len(runs),
                "n_runs_timed": len(times),
                "missing": meta["predictions"]["missing"],
                "fallback": fallback_summary(cells[cells["model"] == m]),
            }
        )
    return cards


def fallback_summary(cells: pd.DataFrame) -> dict[str, Any]:
    """The test-set fallback of one model's `results` rows: IDs given the train-mean fallback in
    total (`n`) and at most per cell (`max`), the cells with any (`cells`) of all (`n_cells`), and
    the lowest test `coverage`."""
    n = cells["n_fallback"].astype(int)
    return {
        "n": int(n.sum()),
        "max": int(n.max()),
        "cells": int((n > 0).sum()),
        "n_cells": len(cells),
        "coverage_min": float(cells["coverage"].min()),
    }


def documents(
    results: views.Results,
    models_dir: Path = DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
) -> dict[str, Any]:
    """Every exported file (path relative to the output directory -> JSON document), except
    `leaderboard.json` (copied as is)."""
    lb = results.leaderboard
    diag = views.diagnostics_table(results)
    held = views.held_out_groups(results)
    held["groups"] = [g[:HELD_OUT_LISTED] for g in held["groups"]]
    docs: dict[str, Any] = {
        "meta.json": meta(results, splits_dir),
        "caveats.json": caveats(results, splits_dir),
        "ranks.json": {
            "ranks": records(views.rank_table(lb)),
            "tau": records(views.tau_table(results).reset_index()),
        },
        "input.json": records(views.input_table(results)),
        "val_test.json": {
            "runs": records(views.val_test_runs(lb)),
            "agreement": records(views.rank_agreement(views.val_test_runs(lb))),
        },
        "diagnostics.json": {
            "cells": records(diag),
            "spearman": {c: views.spearman(diag[c], diag["value"]) for c in views.DIAGNOSTICS},
            "split_stats": records(results.csv("split_stats")),
        },
        "held_out.json": records(held),
        "overfit.json": records(views.overfit_runs(results)),
        "matbench.json": records(views.matbench_table(results)),
        "models.json": model_cards(results, models_dir),
        "elements/mean.json": element_maps(results, None),
    }
    for m in views.models(lb):
        docs[f"parity/{m}.json"] = parity(results, m)
        docs[f"elements/{m}.json"] = element_maps(results, m)
    return docs


def write_site_data(
    results: views.Results,
    out_dir: Path = DEFAULT_SITE_DATA,
    static_dir: Path = DEFAULT_STATIC,
    logo_dir: Path = DEFAULT_LOGO,
    models_dir: Path = DEFAULT_MODELS,
    *,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
) -> list[Path]:
    """Write every file of the module docstring; returns the written (or unchanged) paths."""
    files: Mapping[str, bytes] = {
        "leaderboard.json": (results.root / "leaderboard.json").read_bytes(),
        **{name: dumps(doc) for name, doc in documents(results, models_dir, splits_dir).items()},
    }
    paths = [write_if_changed(out_dir / name, data) for name, data in files.items()]
    for stale in sorted(set(out_dir.rglob("*.json")) - set(paths)):
        stale.unlink()
    paths += [
        write_if_changed(static_dir / "logo" / f, (logo_dir / f).read_bytes()) for f in LOGO_FILES
    ]
    paths += [
        write_if_changed(static_dir / DOWNLOADS_DIR / f, (results.root / f).read_bytes())
        for f in DOWNLOAD_FILES
    ]
    pdir = static_dir / POINTS_DIR
    written = [
        write_if_changed(pdir / name, data)
        for name, data in parity_points(results, models_dir, splits_dir, targets_dir).items()
    ]
    for stale in sorted({f for f in pdir.rglob("*") if f.is_file()} - set(written)):
        stale.unlink()
    return paths + written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--targets", type=Path, default=targets.DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--static", type=Path, default=DEFAULT_STATIC)
    parser.add_argument("--logo", type=Path, default=DEFAULT_LOGO)
    args = parser.parse_args(argv)
    paths = write_site_data(
        views.Results(args.results),
        args.out,
        args.static,
        args.logo,
        args.models,
        splits_dir=args.splits,
        targets_dir=args.targets,
    )
    print(f"{len(paths)} files in {args.out} and {args.static}")


if __name__ == "__main__":
    main()
