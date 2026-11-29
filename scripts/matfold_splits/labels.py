"""Per-material MatFold split labels of all 7 datasets, computed by MatFold itself.

Streams the `index` split CSVs (train + validation + test = the full dataset, top-level files, not
`validated/`) of every dataset from the split archive, runs `MatFold(df, bulk_dict)` on chunks of
materials (the labels are per structure, so chunking does not change them) and writes one table
per dataset, `<out>/<dataset>.csv.gz`, sorted by `mat` number, with MatFold's label columns

    mat_id, composition, chemsys, sgnum, pointgroup, crystalsys, elements, ptgroups

as MatFold computes them (pymatgen `SpacegroupAnalyzer`, symprec 0.1): `sgnum` is the space-group
symbol, `elements` the elements in MatFold's order and `ptgroups` MatFold's `periodictablegroups`
(`group<n>`, sorted), both joined by spaces. `oodmatbench.targets` checks these labels against every
split's MatFold summary and writes them to `data/targets/`.

Needs the pinned environment of this directory (README), because the pymatgen version changes the
symmetry labels; ≈2.5 min on 8 processes (one pass over the 5.2 GB archive).

Usage: python labels.py [--archive data/Zenodo/ood.tar.gz] [--out data/Zenodo/cache/labels]
       [--datasets jdft2d,...] [--workers 8]
"""

from __future__ import annotations

import argparse
import ast
import codecs
import contextlib
import csv
import gzip
import io
import re
import sys
import tarfile
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from MatFold import MatFold

# Archive directory names -> canonical dataset names (oodmatbench.catalog).
DATASETS = {
    "jdft2d": "jdft2d",
    "phonons": "phonons",
    "perovskites": "perovskites",
    "gvrh": "log_gvrh",
    "log_gvrh": "log_gvrh",
    "kvrh": "log_kvrh",
    "log_kvrh": "log_kvrh",
    "mp_gap": "mp_gap",
    "mp_e_form": "mp_e_form",
}
COLUMNS = ("mat_id", "composition", "chemsys", "sgnum", "pointgroup", "crystalsys", "elements")
CHUNK = 2000
_MEMBER = re.compile(
    r"^(?:\./)?(?:matbench_)?(?P<dataset>[^/]+)/"
    r"mf\.index-val_index-test_0\.7-0\.1-0\.2\.(?:train|validation|test)\.csv$"
)


def chunk_labels(rows: list[tuple[str, str]]) -> list[tuple[str, ...]]:
    """MatFold's labels of `(mat_index, structure)` rows, one tuple per row (see `COLUMNS`)."""
    df = pd.DataFrame({"mat_index": [m for m, _ in rows]})
    bulk = {m: ast.literal_eval(s) for m, s in rows}
    with contextlib.redirect_stdout(io.StringIO()):
        mf = MatFold(df, bulk, write_data_checksums=False, seed=0)
    return [
        (
            r["mat_index"],
            *(str(r[c]) for c in COLUMNS[1:-1]),
            " ".join(r["elements"]),
            " ".join(r["periodictablegroups"]),
        )
        for r in mf.df.to_dict("records")
    ]


def _chunks(lines: Iterable[str]) -> list[list[tuple[str, str]]]:
    csv.field_size_limit(sys.maxsize)
    reader = csv.reader(lines)
    header = next(reader)
    i_id, i_s = header.index("mat_index"), header.index("structure")
    out: list[list[tuple[str, str]]] = [[]]
    for r in reader:
        if len(out[-1]) == CHUNK:
            out.append([])
        out[-1].append((r[i_id], r[i_s]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--archive", type=Path, default=Path("data/Zenodo/ood.tar.gz"))
    p.add_argument("--out", type=Path, default=Path("data/Zenodo/cache/labels"))
    p.add_argument("--datasets", help="comma-separated canonical names (default: all 7)")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    wanted = set(args.datasets.split(",")) if args.datasets else set(DATASETS.values())
    results: dict[str, list] = {d: [] for d in wanted}
    with ProcessPoolExecutor(args.workers) as pool, tarfile.open(args.archive, "r|gz") as tar:
        for info in tar:
            m = _MEMBER.match(info.name)
            if m is None or not info.isfile() or DATASETS.get(m["dataset"]) not in wanted:
                continue
            f = tar.extractfile(info)
            if f is None:  # pragma: no cover
                continue
            with f:
                chunks = _chunks(codecs.iterdecode(f, "utf-8"))
            dataset = DATASETS[m["dataset"]]
            print(f"{info.name}: {sum(map(len, chunks))} rows", file=sys.stderr, flush=True)
            results[dataset] += [pool.submit(chunk_labels, c) for c in chunks]
        for dataset, futures in sorted(results.items()):
            rows = [row for fut in futures for row in fut.result()]
            rows.sort(key=lambda r: int(r[0].removeprefix("mat")))
            text = io.StringIO()
            w = csv.writer(text, lineterminator="\n")
            w.writerow((*COLUMNS, "ptgroups"))
            w.writerows(rows)
            path = args.out / f"{dataset}.csv.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))
            print(f"{path}: {len(rows)} materials", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
