"""Find where in the seed-0 `random` stream each archived split was drawn, and its n_test_min.

Each of the 5 datasets' splits was made by one `MatFold(..., seed=0)` instance with sequential
`create_train_validation_test_splits("index", <split>, 0.7, 0.1, 0.2, ...)` calls, so every call
starts at some word offset of the seed-0 Mersenne-Twister stream (see `mt_stream.py`). For each
split this script emulates MatFold v1.3.3's draws in pure Python and records every start offset and
`n_test_min` (1-10) that reproduce the archived train/validation/test IDs exactly:

- naive (random-label) branch: `random.sample` of the non-outlier labels, then the validation draw;
- search branch: `random.shuffle` of the labels, then the first label combination (itertools order,
  sizes n_test_min, n_test_min + 1, ...) covering 0.2 +/- 0.05 of the materials, then the validation
  draw. Candidate starts come from the validation draw, whose offset is found first.

The labels are MatFold's own (`mf.df`), so pymatgen/spglib versions matter (see README.md). Results
are only candidates: `regenerate.py` confirms them with real MatFold runs.

Usage: python find_calls.py OOD_DIR DATASET [--max-offset W] > raw_DATASET.json
       python find_calls.py --merge raw_*.json > calls.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import sys
from pathlib import Path

from common import FRACTIONS, SPLITS, TOLERANCE, archived_ids, matfold_input
from MatFold import MatFold
from mt_stream import sample_at, seed0_words, shuffle_at

MULTI_LABEL = {"elements", "periodictablerows", "periodictablegroups"}
SEARCH_BUDGET = 2_000_000  # label combinations per (offset, n_test_min) before giving up


def labels_per_row(mf: MatFold, split_type: str) -> list[list]:
    col = mf.df.index if split_type == "index" else mf.df[split_type]
    return [list(v) if split_type in MULTI_LABEL else [v] for v in col]


def masks(labels: list[list]) -> dict:
    m: dict = {}
    for i, row in enumerate(labels):
        for x in row:
            m[x] = m.get(x, 0) | (1 << i)
    return m


def naive_setup(labels: list[list], split_type: str) -> tuple[bool, list, int, int]:
    """MatFold's branch for the test split: (naive, population, k, mask of forced-train rows)."""
    n = len(labels)
    possibilities = sorted({x for row in labels for x in row})
    trainval, test = FRACTIONS[0] + FRACTIONS[1], FRACTIONS[2]
    if split_type == "index":
        return True, possibilities, int(len(possibilities) * test / (trainval + test)), 0
    counts = dict.fromkeys(possibilities, 0)
    for row in labels:
        for x in set(row):
            counts[x] += 1
    stats = {p: c / n for p, c in counts.items()}
    average = sum([stats[p] for p in possibilities]) / len(possibilities)
    outliers = {p for p in possibilities if abs(stats[p] - average) > TOLERANCE}
    forced = [i for i, row in enumerate(labels) if any(x in outliers for x in row)]
    forced_fraction = len(set(forced)) / n
    if not forced_fraction < 0.7 * trainval:
        return False, possibilities, 0, 0
    population = [p for p in possibilities if p not in outliers]
    k = int(len(population) * test / (trainval - forced_fraction + test))
    return True, population, k, sum(1 << i for i in forced)


def val_draw(n_trainval: int) -> int:
    trainval = FRACTIONS[0] + FRACTIONS[1]
    tr, va = FRACTIONS[0] / trainval, FRACTIONS[1] / trainval
    return int(n_trainval * va / (tr + va))


def first_fit(order: list, mask: dict, n_rows: int, n_min: int) -> int | str | None:
    """Test-row mask of MatFold's combination search over `order`, None if none fits."""
    tried = 0
    for r in range(n_min, len(order) + 1):
        for idx in itertools.combinations(range(len(order)), r):
            tried += 1
            if tried > SEARCH_BUDGET:
                return "budget"
            m = 0
            for i in idx:
                m |= mask[order[i]]
            if abs(m.bit_count() / n_rows - FRACTIONS[2]) <= TOLERANCE:
                return m
    return None


def find(ood_dir: Path, dataset: str, max_offset: int) -> dict:
    df, bulk = matfold_input(ood_dir, dataset)
    with contextlib.redirect_stdout(io.StringIO()):
        mf = MatFold(df, bulk, write_data_checksums=False, seed=0)
    n_rows = len(mf.df)
    words = seed0_words(max_offset + 60 * n_rows)
    out: dict = {}
    for split_type in SPLITS:
        want = archived_ids(ood_dir, dataset, split_type)
        test_mask = sum(1 << i for i in want["test"])
        trainval = sorted(want["train"] | want["validation"])
        k_val = val_draw(len(trainval))
        labels = labels_per_row(mf, split_type)
        mask = masks(labels)
        naive, population, k_test, forced = naive_setup(labels, split_type)
        # A drawn test label never occurs in a train/validation row that wasn't forced into train.
        free_trainval = {x for i in trainval if not forced >> i & 1 for x in labels[i]}
        test_labels = set(population) - free_trainval
        hits: list[dict] = []
        if naive:
            for w in range(max_offset):
                drawn, pos = sample_at(words, w, population, k_test, test_labels)
                if drawn is None:
                    continue
                m = 0
                for x in drawn:
                    m |= mask[x]
                if m & ~forced != test_mask:
                    continue
                v, end = sample_at(words, pos, trainval, k_val, want["validation"])
                if v is not None and set(v) == want["validation"]:
                    hits.append({"offset": w, "end": end, "n_test_min": list(range(1, 11))})
                    break
        else:
            n_archived = len(
                {x for i in want["test"] for x in labels[i]}
                - {x for i in trainval for x in labels[i]}
            )
            for v_start in range(max_offset):
                v, end = sample_at(words, v_start, trainval, k_val, want["validation"])
                if v is None or set(v) != want["validation"]:
                    continue
                lo = max(0, v_start - 4 * len(population) - 64)
                for w in range(lo, v_start):
                    order, pos = shuffle_at(words, w, population)
                    if pos != v_start:
                        continue
                    # Nothing is forced into train in this branch, so the archived combination
                    # has exactly n_archived labels; a larger n_test_min cannot reproduce it.
                    n_max = min(10, n_archived)
                    fits = {n: first_fit(order, mask, n_rows, n) for n in range(1, n_max + 1)}
                    ns = [n for n, m in fits.items() if m == test_mask]
                    if ns:
                        unknown = [n for n, m in fits.items() if m == "budget"]
                        hits.append(
                            {"offset": w, "end": end, "n_test_min": ns, "undetermined": unknown}
                        )
                if hits:
                    break
        out[SPLITS[split_type]] = {
            "matfold_split_type": split_type,
            "branch": "naive" if naive else "search",
            "candidates": hits,
        }
        print(dataset, split_type, out[SPLITS[split_type]], file=sys.stderr, flush=True)
    return out


def merge(raw_files: list[Path]) -> dict:
    """Turn `find` outputs into calls.json: one offset and n_test_min per split.

    Several offsets can reproduce a split (rejected first words shift the start without changing
    the draw); the first is kept. In the naive branch n_test_min has no effect, so the value the
    mp_gap/mp_e_form JSONs use is recorded (1 for random/composition/chemsys, 10 otherwise); in
    the search branch, the largest reproducing value.
    """
    calls: dict = {}
    for f in raw_files:
        for dataset, splits in json.loads(f.read_text()).items():
            calls[dataset] = {}
            for split, r in splits.items():
                if not r["candidates"]:
                    raise SystemExit(f"{dataset}/{split}: no reproducing start offset found")
                c = r["candidates"][0]
                if r["branch"] == "naive":
                    n = 1 if split in {"random", "composition", "chemsys"} else 10
                else:
                    n = max(c["n_test_min"])
                entry = {
                    "matfold_split_type": r["matfold_split_type"],
                    "branch": r["branch"],
                    "offset": c["offset"],
                    "n_test_min": n,
                    "n_test_min_reproducing": c["n_test_min"],
                }
                if c.get("undetermined"):
                    entry["n_test_min_undetermined"] = c["undetermined"]
                calls[dataset][split] = entry
    return calls


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("ood_dir", type=Path, nargs="?", help="extracted ood.tar.gz (<dataset>/ CSVs)")
    p.add_argument("dataset", nargs="?", help="archive name: jdft2d, phonons, perovskites, ...")
    p.add_argument("--max-offset", type=int, default=80_000, help="largest start offset scanned")
    p.add_argument("--merge", type=Path, nargs="+", help="merge outputs of this script into calls")
    args = p.parse_args()
    if args.merge:
        result = merge(args.merge)
    else:
        if args.ood_dir is None or args.dataset is None:
            p.error("OOD_DIR and DATASET are required unless --merge is given")
        result = {args.dataset: find(args.ood_dir, args.dataset, args.max_offset)}
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
