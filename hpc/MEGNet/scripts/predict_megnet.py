#!/usr/bin/env python
"""Predict the MEGNet train/val/test sets from the saved trained models.

The MEGNet runs saved only the models (``*_trained_model.hdf5`` + ``.hdf5.json``) and
``*_final_metrics.json``, no per-material predictions. This script reloads each model and
predicts every row of the split CSVs it was trained on, in CSV order.

``model.save_model`` was called on the in-memory model right before ``final_metrics.json``
was computed (megnet 1.3.2 ``train()`` checkpoints the best val-MAE model to ``callback/`` but
never restores it), so the recomputed MSE/MAE/R² must match the reported ones. ``metrics.json``
records both and a ``metrics_match`` flag. That check validates the model file, the input CSVs
(validated vs original folder) and the environment together.

One call handles one dataset: each split contains the whole dataset, so each material's
graph is built once (in parallel, with megnet's own ``CrystalGraph`` from the model JSON)
and reused by all split models. Outputs per split, in ``<out_dir>/<split>/``:
``preds_{train,val,test}.csv`` (``mat_index, n_atoms, y_true, y_pred``) and ``metrics.json``
(written last; its presence marks the split done). A material whose graph fails gets an empty
``y_pred`` and ``n_atoms = -1`` and is listed under ``failed_graphs``. Exit code 3 means some
split did not reproduce ``final_metrics.json``.

Example:
  python scripts/predict_megnet.py \
    --data_dir $OOD_DIR/gvrh/validated --models_dir models/gvrh \
    --out_dir results/megnet/gvrh --workers 16
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from ast import literal_eval

import numpy as np
import pandas as pd

SPLITS = [
    "index",
    "composition",
    "chemsys",
    "crystalsys",
    "sgnum",
    "pointgroup",
    "elements",
    "periodictablegroups",
]
# (output name, CSV suffix, final_metrics.json key)
SETS = [("train", "train", "train"), ("val", "validation", "validation"), ("test", "test", "test")]
NON_TARGET_COLS = {"mat_index", "structure", "composition"}
STEM = "mf.index-val_{split}-test_0.7-0.1-0.2"


def struct_hash(s):
    """Hash of species, lattice matrix and fractional coordinates (rounded to 1e-6).
    Ignores float noise and derived fields (xyz, angles): the mp_* composition/chemsys CSVs
    re-serialise identical structures with last-digit differences."""
    d = literal_eval(s)
    sites = d["sites"]
    species = ";".join(
        ",".join(
            f"{sp['element']}:{float(sp['occu']):.6g}:{sp.get('oxidation_state', '')}"
            for sp in site["species"]
        )
        for site in sites
    )
    num = np.concatenate(
        [np.ravel(d["lattice"]["matrix"]), np.ravel([site["abc"] for site in sites])]
    )
    h = hashlib.sha1(species.encode())
    h.update((np.round(num.astype(float), 6) + 0.0).tobytes())  # + 0.0: -0.0 -> 0.0
    return h.hexdigest()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--data_dir", required=True, help="Folder with the split CSVs (validated/ where it exists)"
    )
    p.add_argument(
        "--models_dir", required=True, help="Folder with this dataset's *_trained_model.hdf5(.json)"
    )
    p.add_argument("--out_dir", required=True, help="Output root; one subfolder per split")
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    p.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
        help="Processes for graph building (also TF threads)",
    )
    p.add_argument("--batch_size", type=int, default=128, help="Prediction batch size")
    p.add_argument(
        "--rtol",
        type=float,
        default=1e-4,
        help="Relative tolerance for recomputed vs reported MSE/MAE (absolute for R²)",
    )
    p.add_argument("--force", action="store_true", help="Redo splits whose metrics.json exists")
    return p.parse_args()


def detect_target_col(path):
    cands = [c for c in pd.read_csv(path, nrows=0).columns if c not in NON_TARGET_COLS]
    if len(cands) != 1:
        raise ValueError(f"Cannot auto-detect target column in {path}: {cands}")
    return cands[0]


# ---------- graph building (worker processes) ----------
_CONVERTER = None


def _init_worker(converter_dict):
    global _CONVERTER
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from monty.json import MontyDecoder

    _CONVERTER = MontyDecoder().process_decoded(converter_dict)


def _convert(item):
    """(mat_index, structure string) -> (mat_index, graph dict or None, error or None).

    Parsing mirrors the training script: literal_eval -> Structure.from_dict -> converter.convert.
    """
    from pymatgen.core import Structure

    mid, s = item
    try:
        return mid, _CONVERTER.convert(Structure.from_dict(literal_eval(s))), None
    except Exception as e:  # recorded per material; the metric check exposes any impact
        return mid, None, f"{type(e).__name__}: {e}"


def build_graphs(structures, converter_dict, workers):
    """{mat_index: structure string} -> ({mat_index: graph}, {mat_index: error})."""
    items = list(structures.items())
    graphs, errors = {}, {}
    t0 = time.time()
    chunk = max(1, min(256, len(items) // (4 * max(workers, 1)) or 1))
    # spawn: workers must not inherit a forked TensorFlow runtime
    with mp.get_context("spawn").Pool(
        workers, initializer=_init_worker, initargs=(converter_dict,)
    ) as pool:
        for i, (mid, g, err) in enumerate(pool.imap_unordered(_convert, items, chunksize=chunk), 1):
            if g is None:
                errors[mid] = err
            else:
                graphs[mid] = g
            if i % 20000 == 0:
                print(f"  graphs {i}/{len(items)} ({time.time() - t0:.0f} s)", flush=True)
    print(
        f"Built {len(graphs)} graphs in {time.time() - t0:.0f} s ({len(errors)} failed)", flush=True
    )
    return graphs, errors


# ---------- metrics ----------
def compute_metrics(y, p):
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    err = p - y
    mse = float(np.mean(err**2))
    return {
        "n": int(ok.sum()),
        "n_missing": int((~ok).sum()),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err**2) / np.sum((y - y.mean()) ** 2)),
    }


def compare(recomputed, reported, rtol):
    """Per set: relative diff of mse/mae, absolute diff of r2; overall match flag."""
    diffs, match = {}, True
    for name, _, key in SETS:
        rep, rec = reported[key], recomputed[name]
        d = {m: abs(rec[m] - rep[m]) / max(abs(rep[m]), 1e-12) for m in ("mse", "mae")}
        d["r2_abs"] = abs(rec["r2"] - rep["r2"])
        diffs[name] = d
        match &= (
            d["mse"] <= rtol and d["mae"] <= rtol and d["r2_abs"] <= rtol and rec["n_missing"] == 0
        )
    return diffs, bool(match)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    args = parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    # ---- which splits to run; check inputs before any heavy work ----
    todo = []
    for split in args.splits:
        stem = STEM.format(split=split)
        model = os.path.join(args.models_dir, f"{stem}_trained_model.hdf5")
        need = [model, model + ".json", os.path.join(args.models_dir, f"{stem}_final_metrics.json")]
        need += [os.path.join(args.data_dir, f"{stem}.{suf}.csv") for _, suf, _ in SETS]
        missing = [f for f in need if not os.path.isfile(f)]
        if missing:
            sys.exit(f"FATAL: missing input files for split '{split}': {missing}")
        if os.path.isfile(os.path.join(args.out_dir, split, "metrics.json")) and not args.force:
            print(f"skip {split}: metrics.json exists (use --force to redo)")
            continue
        todo.append(split)
    if not todo:
        print("Nothing to do.")
        return

    # ---- one graph converter for all splits (identical JSONs; checked) ----
    conv_dicts = {}
    for split in todo:
        with open(
            os.path.join(args.models_dir, f"{STEM.format(split=split)}_trained_model.hdf5.json")
        ) as f:
            conv_dicts[split] = json.load(f)["graph_converter"]
    ref = conv_dicts[todo[0]]
    bad = [s for s, d in conv_dicts.items() if d != ref]
    if bad:
        sys.exit(
            f"FATAL: graph converter differs from '{todo[0]}' for splits {bad}; run them separately"
        )
    print(
        f"Graph converter: {ref['@class']} cutoff {ref.get('cutoff')} "
        f"({ref['nn_strategy']['@class']})"
    )

    # ---- read CSVs; collect each material's structure once ----
    target_col, frames, structures, hashes = None, {}, {}, {}  # hashes: lazily, on string mismatch
    for split in todo:
        stem = STEM.format(split=split)
        for name, suf, _ in SETS:
            path = os.path.join(args.data_dir, f"{stem}.{suf}.csv")
            tcol = detect_target_col(path)
            if target_col not in (None, tcol):
                sys.exit(f"FATAL: target '{tcol}' in {path} differs from '{target_col}'")
            target_col = tcol
            df = pd.read_csv(
                path, usecols=["mat_index", "structure", tcol], dtype={"mat_index": str}
            )
            if (
                df["mat_index"].duplicated().any()
                or df[tcol].isna().any()
                or df["structure"].isna().any()
            ):
                sys.exit(f"FATAL: duplicate mat_index or NaN target/structure in {path}")
            for mid, s in zip(df["mat_index"], df["structure"], strict=True):
                first = structures.setdefault(mid, s)
                if s != first:
                    try:
                        if mid not in hashes:
                            hashes[mid] = struct_hash(first)
                        same = struct_hash(s) == hashes[mid]
                    except Exception as e:
                        sys.exit(f"FATAL: mat_index {mid}: unparsable structure ({path}): {e}")
                    if not same:
                        sys.exit(
                            f"FATAL: mat_index {mid} has different structures across split files "
                            f"({path})"
                        )
            frames[(split, name)] = df[["mat_index", tcol]].rename(columns={tcol: "y_true"})
    print(
        f"Target '{target_col}': {len(structures)} unique materials over {len(todo)} split(s)",
        flush=True,
    )

    graphs, errors = build_graphs(structures, ref, args.workers)
    del structures
    if errors:
        print(f"WARNING: {len(errors)} graphs failed, e.g. {list(errors.items())[:3]}")

    # ---- predict with each split model ----
    import warnings

    import tensorflow as tf

    tf.get_logger().setLevel(
        "ERROR"
    )  # optimizer-state and retracing warnings are irrelevant for inference
    warnings.filterwarnings("ignore", message="The initializer GlorotUniform is unseeded")
    tf.config.threading.set_intra_op_parallelism_threads(args.workers)
    import megnet
    from megnet.models import MEGNetModel

    versions = {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "megnet": getattr(megnet, "__version__", "?"),
        "numpy": np.__version__,
    }
    try:
        import pymatgen.core

        versions["pymatgen"] = pymatgen.core.__version__
    except Exception:
        pass

    any_mismatch = False
    for split in todo:
        t0 = time.time()
        stem = STEM.format(split=split)
        model_path = os.path.join(args.models_dir, f"{stem}_trained_model.hdf5")
        with open(os.path.join(args.models_dir, f"{stem}_final_metrics.json")) as f:
            reported = json.load(f)
        tf.keras.backend.clear_session()
        model = MEGNetModel.from_file(model_path)

        out = os.path.join(args.out_dir, split)
        os.makedirs(out, exist_ok=True)
        recomputed = {}
        for name, _, _ in SETS:
            df = frames[(split, name)].copy()
            ok = [m for m in df["mat_index"] if m in graphs]
            pred = (
                dict(
                    zip(
                        ok,
                        np.ravel(
                            model.predict_graphs(
                                [graphs[m] for m in ok], batch_size=args.batch_size
                            )
                        ),
                        strict=True,
                    )
                )
                if ok
                else {}
            )
            # y_true keeps full float64 precision; y_pred is float32 (model output),
            # written as shortest repr
            df["y_pred"] = np.array(
                [pred.get(m, np.nan) for m in df["mat_index"]], dtype=np.float32
            )
            df.insert(
                1,
                "n_atoms",
                [len(graphs[m]["atom"]) if m in graphs else -1 for m in df["mat_index"]],
            )
            df.to_csv(os.path.join(out, f"preds_{name}.csv"), index=False)
            recomputed[name] = compute_metrics(
                df["y_true"].to_numpy(float), df["y_pred"].to_numpy(float)
            )

        diffs, match = compare(recomputed, reported, args.rtol)
        any_mismatch |= not match
        in_split = set().union(*(frames[(split, n)]["mat_index"] for n, _, _ in SETS))
        failed = sorted(m for m in errors if m in in_split)
        meta = {
            "model": "megnet",
            "dataset_dir": os.path.abspath(args.data_dir),
            "split": split,
            "target": target_col,
            "model_file": os.path.abspath(model_path),
            "model_sha256": sha256(model_path),
            "metrics": recomputed,
            "reported_final_metrics": reported,
            "diff_vs_reported": diffs,
            "rtol": args.rtol,
            "metrics_match": match,
            "failed_graphs": {m: errors[m] for m in failed},
            "saved_checkpoint": (
                "final-epoch in-memory model (megnet 1.3.2 train() does not restore the "
                "best val-MAE checkpoint); early stop if val MAE stalls for 500 epochs"
            ),
            "versions": versions,
            "seconds": round(time.time() - t0, 1),
        }
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(meta, f, indent=2)
        maes = " ".join(
            f"{n} {recomputed[n]['mae']:.5g} (rep {reported[k]['mae']:.5g})" for n, _, k in SETS
        )
        print(
            f"{split:20s} {'OK ' if match else 'MISMATCH'} MAE {maes} | {time.time() - t0:.0f} s",
            flush=True,
        )
        del model

    if any_mismatch:
        print(
            "WARNING: some splits do not reproduce final_metrics.json; see diff_vs_reported in "
            "metrics.json"
        )
        sys.exit(3)


if __name__ == "__main__":
    main()
