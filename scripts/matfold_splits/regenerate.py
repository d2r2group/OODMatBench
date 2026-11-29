"""Regenerate the archived MatFold splits from `calls.json`; write MatFold's `.json` files.

For every (dataset, split) in `calls.json`, sets Python's `random` to the recorded offset of the
seed-0 stream, runs MatFold v1.3.3's `create_train_validation_test_splits("index", <split>, 0.7,
0.1, 0.2, n_test_min=...)` on one `MatFold(..., seed=0)` instance per dataset, and checks that the
train/validation/test IDs equal the archived CSVs. Exits with status 1 if any split differs.

With --out, writes the two files MatFold produced for each split to
`<out>/<dataset>/<split>/matfold.json` and `matfold.summary.json` (canonical names), without
`split_parameters.output_dir` (the temporary directory used here; `MatFold.from_json` then writes
to the current directory).
`MatFold.from_json` on these files starts a fresh seed-0 instance, so it reproduces only splits
whose recorded offset is 0; the others need this script.

Usage: python regenerate.py OOD_DIR calls.json [--out data/splits] [--datasets jdft2d,...]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

from common import DATASETS, FRACTIONS, SETS, archived_ids, mat_number, matfold_input
from MatFold import MatFold
from mt_stream import advance_to


def regenerate(ood_dir: Path, dataset: str, calls: dict, out: Path | None) -> list[str]:
    df, bulk = matfold_input(ood_dir, dataset)
    with contextlib.redirect_stdout(io.StringIO()):
        mf = MatFold(df, bulk, write_data_checksums=False, seed=0)
    failures = []
    for split, call in sorted(calls.items(), key=lambda kv: kv[1]["offset"]):
        split_type = call["matfold_split_type"]
        with tempfile.TemporaryDirectory() as tmp:
            advance_to(call["offset"])
            with contextlib.redirect_stdout(io.StringIO()):
                train, val, test = mf.create_train_validation_test_splits(
                    "index", split_type, *FRACTIONS, n_test_min=call["n_test_min"], output_dir=tmp
                )
            got = {
                s: set(mat_number(d.iloc[:, 0]))
                for s, d in zip(SETS, (train, val, test), strict=True)
            }
            ok = got == archived_ids(ood_dir, dataset, split_type)
            print(
                f"{dataset:12} {split:12} offset {call['offset']:6}  n_test_min "
                f"{call['n_test_min']:2}  {'OK' if ok else 'MISMATCH'}",
                flush=True,
            )
            if not ok:
                failures.append(f"{dataset}/{split}")
            elif out is not None:
                dest = out / DATASETS[dataset] / split
                dest.mkdir(parents=True, exist_ok=True)
                stem = f"mf.index-val_{split_type}-test_0.7-0.1-0.2"
                params = json.loads((Path(tmp) / f"{stem}.json").read_text())
                del params["split_parameters"]["output_dir"]
                (dest / "matfold.json").write_text(json.dumps(params, indent=4) + "\n")
                shutil.copyfile(Path(tmp) / f"{stem}.summary.json", dest / "matfold.summary.json")
    return failures


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("ood_dir", type=Path, help="extracted ood.tar.gz (contains <dataset>/ CSVs)")
    p.add_argument("calls", type=Path, help="calls.json (offset and n_test_min per split)")
    p.add_argument("--out", type=Path, help="write matfold.json/.summary.json under this directory")
    p.add_argument("--datasets", help="comma-separated archive names (default: all in calls.json)")
    args = p.parse_args()
    calls = json.loads(args.calls.read_text())
    datasets = args.datasets.split(",") if args.datasets else list(calls)
    failures = [f for d in datasets for f in regenerate(args.ood_dir, d, calls[d], args.out)]
    n = sum(len(calls[d]) for d in datasets)
    differ = f"; differ: {failures}" if failures else ""
    print(f"{n - len(failures)}/{n} splits reproduced{differ}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
