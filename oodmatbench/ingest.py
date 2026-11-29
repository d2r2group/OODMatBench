"""Ingest the archived per-material predictions into `models/<model>/predictions/`.

One reader per source archive in `data/Zenodo/` (the archived outputs of the original training
runs: `<model>.tar.gz`, coGN and coNGN together in `coGN_coNGN.tar.gz`) turns each (model,
dataset, split) run into a table `mat_id, set, y_true, y_pred [, y_std]` plus the run's own
metrics file. Every run is checked against the canonical split (`oodmatbench.splitcsv`,
validated CSVs where they exist) before anything is written:

- val and test predictions exist (train is optional); each set's IDs equal the canonical set's
  IDs (CrabNet: minus the single-element materials it drops, see `_crabnet`), with no duplicates
  and no overlap between sets;
- the archived `y_true` equals the canonical target within `Y_TRUE_TOL` times the set's max |y|;
- MAE/RMSE/R² recomputed from the predictions reproduce the run's archived metrics (MEGNet: the
  original training's `final_metrics.json`, not the metrics regenerated with these predictions).

Val/test predictions go to `models/<model>/predictions/<dataset>/<split>.csv.gz`, train-set
predictions (where archived) to the same path under the Zenodo staging root. `models/<model>/
runs.csv` records per run the evaluated set sizes, canonical IDs without a prediction, training
time where the archive records it, the check results and, for runs without archived train
predictions, the run's archived train MAE/RMSE/R² (`train_mae`, `train_rmse`, `train_r2`; read by
`oodmatbench.trainmetrics`).

CrabNet outputs carry no IDs: rows are matched to the canonical CSV by order, after dropping
single-element compositions (CrabNet's `drop_unary`), and the match is verified row by row on
composition and target.

Usage: `python -m oodmatbench.ingest [MODEL ...] [--zenodo DIR] [--cache DIR] [--models DIR]
[--staging DIR]` (defaults: all models with archives, `data/Zenodo`,
`data/Zenodo/cache/split_csvs`, `models`, `data/Zenodo/staging/models`)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import tarfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oodmatbench import metrics, predictions, splitcsv
from oodmatbench.catalog import (
    DATASETS,
    SETS,
    SPLITS,
    canonical_dataset,
    canonical_metric,
    canonical_set,
    canonical_split,
)

DEFAULT_ZENODO = Path("data/Zenodo")
DEFAULT_MODELS = Path("models")
DEFAULT_STAGING = Path("data/Zenodo/staging/models")
GIT_SETS = ("val", "test")
TRAIN_METRICS = ("mae", "rmse", "r2")
TRAIN_METRICS_COLUMNS = tuple(f"train_{m}" for m in TRAIN_METRICS)
RUNS_COLUMNS = (
    "dataset",
    "split",
    "n_train",
    "n_val",
    "n_test",
    "n_val_missing",
    "n_test_missing",
    "train_time_s",
    "y_true_max_abs_diff",
    "metrics_max_diff",
    *TRAIN_METRICS_COLUMNS,
)

# Tolerance of the y_true check, relative to the largest |target| of the set: archives store y_true
# as float32, some after a float32 standardize/unstandardize round trip (SchNet), whose absolute
# error scales with the target's magnitude rather than each value.
Y_TRUE_TOL = 1e-6
# Recomputed vs archived metrics: relative for MAE/RMSE, absolute for R².
METRICS_TOL = 1e-4


@dataclass
class Run:
    """One archived (model, dataset, split) run."""

    model: str
    dataset: str
    split: str
    preds: pd.DataFrame  # mat_id, set, y_true, y_pred [, y_std]
    archived: dict[str, dict[str, float]]  # set -> metric -> value, as archived
    train_time_s: float | None = None
    n_train: int | None = None  # training-set size if no train predictions are archived
    notes: list[str] = field(default_factory=list)


Members = Mapping[str, bytes]


def read_members(archive: Path, keep: Callable[[str], bool]) -> dict[str, bytes]:
    """Stream `archive` once and return the bytes of the regular members `keep` accepts.

    Member names are returned without a leading `./`.
    """
    out = {}
    with tarfile.open(archive, "r|gz") as tar:
        for info in tar:
            name = info.name.removeprefix("./")
            if info.isfile() and keep(name):
                f = tar.extractfile(info)
                if f is not None:
                    out[name] = f.read()
    return out


def _csv(data: bytes, **kwargs: Any) -> pd.DataFrame:
    df: pd.DataFrame = pd.read_csv(io.BytesIO(data), keep_default_na=False, **kwargs)
    return df


def _metrics(raw: Mapping[str, Any]) -> dict[str, float]:
    """`{"MAE": .., "R2": .., "n": ..}` -> `{"mae": .., "r2": ..}` (other keys dropped)."""
    out = {}
    for key, value in raw.items():
        try:
            out[canonical_metric(key)] = float(value)
        except ValueError:
            continue
    return out


def _pred_table(members: Members, paths: Mapping[str, str]) -> pd.DataFrame:
    """Concatenate `mat_index, y_true, y_pred` CSVs, one per set, into the run table."""
    parts = []
    for s, path in paths.items():
        df = _csv(members[path], dtype={"mat_index": str})
        parts.append(
            pd.DataFrame(
                {
                    "mat_id": df["mat_index"],
                    "set": s,
                    "y_true": df["y_true"],
                    "y_pred": df["y_pred"],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _run_dirs(members: Members, pattern: str) -> Iterator[tuple[re.Match[str], str]]:
    """`(match, directory)` for every directory whose `metrics.json` matches `pattern`."""
    rx = re.compile(pattern)
    for name in sorted(members):
        if name.endswith("/metrics.json") and (m := rx.match(name.removesuffix("/metrics.json"))):
            yield m, name.removesuffix("/metrics.json")


def _cluster_runs(members: Members, model: str, root: str, seed_dir: str) -> Iterator[Run]:
    """MEGNet / SchNet / CGCNN runs from Peter's cluster archives (`preds_{set}.csv`)."""
    for m, d in _run_dirs(members, rf"^{root}/(?P<ds>[^/]+)/(?P<split>[^/]+){seed_dir}$"):
        meta = json.loads(members[f"{d}/metrics.json"])
        # MEGNet: check against the original training's final_metrics.json (copied into
        # `reported_final_metrics`), not the metrics regenerated from these same predictions.
        by_set = meta.get("reported_final_metrics", meta)
        time = meta.get("elapsed_seconds")  # SchNet: whole run in one job; CGCNN: last job only
        yield Run(
            model=model,
            dataset=canonical_dataset(m["ds"]),
            split=canonical_split(m["split"]),
            preds=_pred_table(members, {s: f"{d}/preds_{s}.csv" for s in SETS}),
            archived={canonical_set(s): _metrics(v) for s, v in by_set.items() if s in _SET_KEYS},
            train_time_s=None if model == "MEGNet" or time is None else float(time),
        )


_SET_KEYS = frozenset({"train", "val", "validation", "test"})


def _megnet(members: Members) -> Iterator[Run]:
    return _cluster_runs(members, "MEGNet", "results/megnet", "")


def _schnet(members: Members) -> Iterator[Run]:
    return _cluster_runs(members, "SchNet", "results/schnet_pbc", "/seed17")


def _cgcnn(members: Members) -> Iterator[Run]:
    return _cluster_runs(members, "CGCNN", "results/cgcnn", "/seed17")


def _kgcnn(members: Members, model: str) -> Iterator[Run]:
    """coGN / coNGN runs (`coGN_coNGN.tar.gz`, `<dataset>__<split>__<model>/`)."""
    for m, d in _run_dirs(members, rf"^(?P<ds>[^/]+)__(?P<split>[^/]+)__{model}$"):
        meta = json.loads(members[f"{d}/metrics.json"])
        yield Run(
            model=model,
            dataset=canonical_dataset(m["ds"]),
            split=canonical_split(m["split"]),
            preds=_pred_table(members, {s: f"{d}/predictions_{s}.csv" for s in SETS}),
            archived={s: _metrics(meta[s]) for s in SETS},
            train_time_s=float(meta["meta"]["train_time_s"]),
        )


def _cogn(members: Members) -> Iterator[Run]:
    return _kgcnn(members, "coGN")


def _congn(members: Members) -> Iterator[Run]:
    return _kgcnn(members, "coNGN")


def _ammexpress(members: Members) -> Iterator[Run]:
    """AMMExpress runs (`AMMExpress.tar.gz`); val/test predictions only."""
    pattern = r"^results/ammexpress/(?P<ds>[^/]+)/(?P<split>[a-z]+?)(?:_validated)?/seed42$"
    for m, d in _run_dirs(members, pattern):
        meta = json.loads(members[f"{d}/metrics.json"])
        yield Run(
            model="AMMExpress",
            dataset=canonical_dataset(m["ds"]),
            split=canonical_split(m["split"]),
            preds=_pred_table(members, {s: f"{d}/preds_{s}.csv" for s in GIT_SETS}),
            archived={s: _metrics(meta[s]) for s in SETS},
            train_time_s=float(meta["elapsed_seconds"]),
            n_train=int(meta["train"]["n"]),
        )


_CRABNET_SPLITS = {"comp": "composition"}
_ELEMENT = re.compile(r"[A-Z][a-z]?")


def targets_match(y_archived: np.ndarray, y_canonical: np.ndarray) -> np.ndarray:
    """Elementwise: archived target equals the canonical one within `Y_TRUE_TOL` (see there)."""
    scale = float(np.max(np.abs(y_canonical), initial=0.0))
    ok: np.ndarray = np.abs(y_archived - y_canonical) <= Y_TRUE_TOL * max(scale, 1e-12)
    return ok


def is_unary(composition: str) -> bool:
    """True if `composition` (a formula like `Fe2O3`) contains a single element."""
    return len(set(_ELEMENT.findall(composition))) == 1


def _crabnet_ids(out: pd.DataFrame, canon: pd.DataFrame, where: str) -> pd.Series:
    """`mat_id` of each CrabNet output row, matched by order to the non-unary canonical rows."""
    keep = canon.sort_values("row")
    keep = keep[~keep["composition"].map(is_unary)]
    if len(keep) != len(out):
        raise ValueError(
            f"{where}: {len(out)} CrabNet rows vs {len(keep)} non-unary canonical rows"
        )
    comp_ok = keep["composition"].to_numpy() == out["composition"].astype(str).to_numpy()
    y_ok = targets_match(out["target"].to_numpy(float), keep["y_true"].to_numpy())
    if not (comp_ok.all() and y_ok.all()):
        bad = int(np.flatnonzero(~(comp_ok & y_ok))[0])
        raise ValueError(f"{where}: row {bad} does not match the canonical row by order")
    return pd.Series(keep["mat_id"].to_numpy(), index=out.index)


def _crabnet(members: Members, cache: Path) -> Iterator[Run]:
    """CrabNet runs (`CrabNet.tar.gz`, `crabnet/outputs/<dataset>/<prefix>_{set}_output.csv`)."""
    for name in sorted(members):
        m = re.match(r"^crabnet/outputs/(?P<ds>[^/]+)/(?P<prefix>[^_/]+)_metrics\.csv$", name)
        if m is None:
            continue
        dataset = canonical_dataset(m["ds"])
        split = canonical_split(_CRABNET_SPLITS.get(m["prefix"], m["prefix"]))
        canon = splitcsv.canonical_table(cache, dataset, split)
        parts = []
        for s in SETS:
            out = _csv(members[f"crabnet/outputs/{m['ds']}/{m['prefix']}_{s}_output.csv"])
            ids = _crabnet_ids(out, canon[canon["set"] == s], f"CrabNet {dataset}/{split}/{s}")
            parts.append(
                pd.DataFrame(
                    {
                        "mat_id": ids,
                        "set": s,
                        "y_true": out["target"],
                        "y_pred": out["pred-0"],
                        "y_std": out["uncertainty"],
                    }
                )
            )
        table = _csv(members[name])
        archived = {
            canonical_set(r["split"]): _metrics({"r2": r["r2"], "rmse": r["rmse"]})
            for _, r in table.iterrows()
        }
        yield Run("CrabNet", dataset, split, pd.concat(parts, ignore_index=True), archived)


@dataclass(frozen=True)
class Source:
    """Where a model's runs are archived and how to read them."""

    archive: str
    keep: Callable[[str], bool]
    read: Callable[[Members, Path], Iterator[Run]]


def _ignore_cache(reader: Callable[[Members], Iterator[Run]]) -> Callable[..., Iterator[Run]]:
    return lambda members, _cache: reader(members)


def _results_file(prefix: str) -> Callable[[str], bool]:
    return lambda n: n.startswith(prefix) and n.endswith((".csv", ".json"))


SOURCES: dict[str, Source] = {
    "CrabNet": Source(
        "CrabNet.tar.gz",
        lambda n: n.startswith("crabnet/outputs/") and n.endswith(".csv"),
        _crabnet,
    ),
    "AMMExpress": Source(
        "AMMExpress.tar.gz", _results_file("results/ammexpress/"), _ignore_cache(_ammexpress)
    ),
    "MEGNet": Source("MEGNet.tar.gz", _results_file("results/megnet/"), _ignore_cache(_megnet)),
    "SchNet": Source(
        "SchNet.tar.gz",
        lambda n: (
            n.startswith("results/schnet_pbc/") and ("/preds_" in n or n.endswith("metrics.json"))
        ),
        _ignore_cache(_schnet),
    ),
    "CGCNN": Source(
        "CGCNN.tar.gz",
        lambda n: n.startswith("results/cgcnn/") and ("/preds_" in n or n.endswith("metrics.json")),
        _ignore_cache(_cgcnn),
    ),
    "coGN": Source(
        "coGN_coNGN.tar.gz",
        lambda n: n.split("/")[0].endswith("__coGN") and n.endswith((".csv", ".json")),
        _ignore_cache(_cogn),
    ),
    "coNGN": Source(
        "coGN_coNGN.tar.gz",
        lambda n: n.split("/")[0].endswith("__coNGN") and n.endswith((".csv", ".json")),
        _ignore_cache(_congn),
    ),
}


def recompute(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE and R² of one set (`oodmatbench.metrics.regression`)."""
    return metrics.regression(y_true, y_pred)


@dataclass(frozen=True)
class Check:
    """Result of checking one run against its canonical split."""

    n: dict[str, int]  # evaluated rows per set (train: predictions or the archived size)
    missing: dict[str, int]  # canonical IDs without a prediction, per set
    y_true_max_abs_diff: float
    metrics_max_diff: float


def check(run: Run, canon: pd.DataFrame, *, allow_missing: frozenset[str] = frozenset()) -> Check:
    """Verify `run` against the canonical split table `canon`; raise `ValueError` on failure.

    Val and test predictions are required, train predictions optional. `allow_missing` =
    canonical IDs the model may lack (CrabNet's single-element materials).
    """
    where = f"{run.model} {run.dataset}/{run.split}"
    preds = run.preds
    dup = preds["mat_id"].duplicated()
    if dup.any():
        raise ValueError(f"{where}: duplicate mat_id {sorted(set(preds.loc[dup, 'mat_id']))[:5]}")
    n, missing, dy, dm = {}, {}, 0.0, 0.0
    for s in SETS:
        got = preds[preds["set"] == s]
        want = canon[canon["set"] == s].set_index("mat_id")
        if got.empty:
            if s != "train":
                raise ValueError(f"{where}/{s}: no predictions")
            n[s] = run.n_train or 0
            missing[s] = 0
            continue
        unknown = set(got["mat_id"]) - set(want.index)
        lacking = set(want.index) - set(got["mat_id"])
        if unknown or lacking - allow_missing:
            raise ValueError(
                f"{where}/{s}: {len(unknown)} IDs not in the canonical set, "
                f"{len(lacking - allow_missing)} canonical IDs missing"
            )
        y_canon = want.loc[got["mat_id"], "y_true"].to_numpy()
        y_arch = got["y_true"].to_numpy(float)
        if not targets_match(y_arch, y_canon).all():
            raise ValueError(f"{where}/{s}: archived y_true differs from the canonical target")
        dy = max(dy, float(np.max(np.abs(y_arch - y_canon))))
        ours = recompute(y_arch, got["y_pred"].to_numpy(float))
        for metric, value in run.archived.get(s, {}).items():
            diff = abs(ours[metric] - value)
            diff = diff if metric == "r2" else diff / abs(value)
            if diff > METRICS_TOL:
                raise ValueError(
                    f"{where}/{s}: recomputed {metric} {ours[metric]:.6g} vs archived {value:.6g}"
                )
            dm = max(dm, diff)
        n[s], missing[s] = len(got), len(lacking)
    return Check(n, missing, dy, dm)


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.3g}"


def ingest_model(
    model: str,
    zenodo: Path = DEFAULT_ZENODO,
    cache: Path = splitcsv.DEFAULT_CACHE,
    models: Path = DEFAULT_MODELS,
    staging: Path = DEFAULT_STAGING,
    members: Members | None = None,
) -> list[tuple[Run, Check]]:
    """Read, check and write every run of `model`; return the runs with their check results.

    Raises `ValueError` before writing anything if a run fails its checks or the archive does not
    hold exactly one run per (dataset, split).
    """
    src = SOURCES[model]
    if members is None:
        members = read_members(zenodo / src.archive, src.keep)
    results = []
    for run in src.read(members, cache):
        canon = splitcsv.canonical_table(cache, run.dataset, run.split)
        allow: frozenset[str] = frozenset()
        if model == "CrabNet":
            allow = frozenset(canon.loc[canon["composition"].map(is_unary), "mat_id"])
        results.append((run, check(run, canon, allow_missing=allow)))
    keys = sorted((r.dataset, r.split) for r, _ in results)
    expected = [(d, s) for d in DATASETS for s in SPLITS]  # catalog order, also of runs.csv
    if keys != sorted(expected):
        missing = sorted(set(expected) - set(keys))
        raise ValueError(
            f"{model}: expected one run per (dataset, split), got {len(keys)}; missing {missing}"
        )
    order = {key: i for i, key in enumerate(expected)}
    results.sort(key=lambda rc: order[(rc[0].dataset, rc[0].split)])
    rows = []
    for run, chk in results:
        cols = ["mat_id", "set", "y_pred", *(["y_std"] if "y_std" in run.preds else [])]
        out = run.preds[cols]
        git = out[out["set"].isin(GIT_SETS)]
        predictions.write(git, predictions.prediction_path(models, model, run.dataset, run.split))
        train = out[out["set"] == "train"]
        archived_train: Mapping[str, float] = {}
        if train.empty:
            archived_train = run.archived.get("train", {})
        else:
            path = predictions.prediction_path(staging, model, run.dataset, run.split)
            predictions.write(train, path)
        rows.append(
            {
                "dataset": run.dataset,
                "split": run.split,
                **{f"n_{s}": chk.n[s] for s in SETS},
                "n_val_missing": chk.missing["val"],
                "n_test_missing": chk.missing["test"],
                "train_time_s": "" if run.train_time_s is None else f"{run.train_time_s:.1f}",
                "y_true_max_abs_diff": _fmt(chk.y_true_max_abs_diff),
                "metrics_max_diff": _fmt(chk.metrics_max_diff),
                **{
                    f"train_{m}": repr(archived_train[m]) if m in archived_train else ""
                    for m in TRAIN_METRICS
                },
            }
        )
    path = models / model / "runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, RUNS_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return results


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*", metavar="MODEL", help=f"any of {list(SOURCES)}")
    parser.add_argument("--zenodo", type=Path, default=DEFAULT_ZENODO)
    parser.add_argument("--cache", type=Path, default=splitcsv.DEFAULT_CACHE)
    parser.add_argument("--models", dest="models_dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--staging", type=Path, default=DEFAULT_STAGING)
    args = parser.parse_args(argv)
    unknown = set(args.models) - set(SOURCES)
    if unknown:
        parser.error(f"no archive reader for {sorted(unknown)}")
    for model in args.models or SOURCES:
        results = ingest_model(model, args.zenodo, args.cache, args.models_dir, args.staging)
        dy = max(c.y_true_max_abs_diff for _, c in results)
        dm = max(c.metrics_max_diff for _, c in results)
        miss = sum(c.missing["test"] for _, c in results)
        print(
            f"{model}: {len(results)} runs, max |Δy_true| {dy:.2g}, max metric Δ {dm:.2g}, "
            f"{miss} canonical test IDs without prediction",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
