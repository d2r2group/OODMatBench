"""Canonical split files in `data/splits/<dataset>/<split>/` and the record of excluded IDs.

Per (dataset, split) `write_splits` writes

- `train_ids.txt`, `val_ids.txt`, `test_ids.txt`: one `mat_id` per line in the CSV row order of the
  canonical split (`oodmatbench.splitcsv`: the `validated/` variant where it exists);
- `matfold.json`, `matfold.summary.json`: MatFold's own output. mp_gap and mp_e_form: from the
  split archive. The other five datasets: written by `scripts/matfold_splits/regenerate.py` and
  required to exist. `matfold.json` drops `split_parameters.output_dir` (the generating machine's
  path; `MatFold.from_json` then writes to the current directory) and is written with indent 4 and
  a trailing newline; the summary is copied byte for byte;
- `held_out_groups.txt`: the summary's `test_set_labels`, one per line in MatFold's order (for
  `random`, whose labels are row numbers, the `mat_id`s of the canonical test set);

and `data/splits/excluded_ids.csv` (`dataset, mat_id, splits, reason`): IDs of the original
MatFold split that the canonical (validated) split drops, with the reason (`REASONS`).

Checks before anything is written (`ValueError` on any failure):

- the summary describes the original split: split type, fractions and train/val/test sizes;
- the validated split is the original minus some IDs (same sets and row order);
- the dropped IDs are exactly the known ones (`EMPTY_GRAPH`, `ELEMENTS_ONLY`);
- `random`: the labels are the row numbers of the original test set;
- `composition`, `chemsys`, `elements`: every held-out label has a canonical test material and
  every canonical test material falls in a held-out label (labels from the original CSV's
  composition); the symmetry and periodic-table-group labels are not recomputed.

Usage: `python -m oodmatbench.splits [--archive TAR] [--cache DIR] [--out DIR]`
(defaults `data/Zenodo/ood.tar.gz`, `data/Zenodo/cache/split_csvs`, `data/splits`)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import tarfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from oodmatbench import splitcsv
from oodmatbench.catalog import DATASETS, SETS, SPLITS, canonical_dataset, canonical_split

DEFAULT_OUT = Path("data/splits")
FRACTIONS = {"train_fraction": 0.7, "validation_fraction": 0.1, "test_fraction": 0.2}
# Datasets whose MatFold files come from the split archive (the others: regenerate.py).
ARCHIVED_MATFOLD = frozenset({"mp_gap", "mp_e_form"})
# Canonical split name -> MatFold split type.
MATFOLD_SPLIT = {
    "random": "index",
    "composition": "composition",
    "chemsys": "chemsys",
    "sgnum": "sgnum",
    "pointgroup": "pointgroup",
    "crystalsys": "crystalsys",
    "elements": "elements",
    "ptgroups": "periodictablegroups",
}

REASONS = {
    "empty_graph": "no atom pair within 5 Å (periodic): empty MEGNet graph at a 5 Å cutoff",
    "elements_only": "dropped from the elements split only; no structural or target defect found",
}
# Dropped from all 8 validated splits: materials with no neighbour within 5 Å. Verified on the
# structures of the original CSVs: exactly these IDs have zero atom pairs within 5 Å.
EMPTY_GRAPH: dict[str, frozenset[str]] = {
    "log_gvrh": frozenset({"mat9440", "mat9458", "mat9723", "mat9762"}),
    "log_kvrh": frozenset({"mat9440", "mat9458", "mat9723", "mat9762"}),
    "mp_gap": frozenset(
        f"mat{n}"
        for n in (
            *(9760, 25499, 25706, 26465, 26466, 26792, 27482, 27826, 28830, 29210, 29217),
            *(29734, 31464, 32243, 32322, 32424, 33189, 33463, 34879, 35242, 35440, 35443),
            *(36237, 37283),
        )
    ),
    "mp_e_form": frozenset(
        f"mat{n}"
        for n in (
            *(901, 1127, 1556, 2415, 2463, 6504, 6506, 8803, 9927, 9929, 9939, 10177, 10252),
            *(10320, 10356, 10358, 10361, 10362, 10363, 10367, 10372, 10431, 10695, 10730),
            *(10816, 10819, 10825, 10833, 10850, 10855, 10884),
        )
    ),
}
# Dropped from one split only (I6): three mp_e_form validation materials of `elements`.
ELEMENTS_ONLY: dict[tuple[str, str], frozenset[str]] = {
    ("mp_e_form", "elements"): frozenset({"mat58250", "mat65666", "mat66650"}),
}

_ARCHIVE_JSON = re.compile(
    r"^(?:\./)?(?P<dataset>[^/]+)/"
    r"mf\.index-val_(?P<split>[a-z]+)-test_0\.7-0\.1-0\.2\.(?P<kind>json|summary\.json)$"
)
_ELEMENT = re.compile(r"[A-Z][a-z]?")


def mat_number(mat_id: str) -> int:
    """`mat123` -> 123."""
    return int(mat_id.removeprefix("mat"))


def archived_matfold(archive: Path) -> dict[tuple[str, str], dict[str, bytes]]:
    """MatFold `.json` and `.summary.json` of the split archive, by (dataset, split).

    Values map `matfold.json` / `matfold.summary.json` to the file's bytes. Streams the archive
    once and skips the CSVs without reading them.
    """
    files: dict[tuple[str, str], dict[str, bytes]] = {}
    with tarfile.open(archive, "r|gz") as tar:
        for info in tar:
            m = _ARCHIVE_JSON.match(info.name)
            if m is None or not info.isfile():
                continue
            f = tar.extractfile(info)
            if f is None:  # pragma: no cover - regular members always have a file object
                continue
            key = (canonical_dataset(m["dataset"]), canonical_split(m["split"]))
            files.setdefault(key, {})[f"matfold.{m['kind']}"] = f.read()
    return files


def redact_matfold_json(data: bytes) -> bytes:
    """`matfold.json` without `split_parameters.output_dir`, as indented JSON with a newline."""
    params = json.loads(data)
    params["split_parameters"].pop("output_dir", None)
    return (json.dumps(params, indent=4) + "\n").encode()


def _elements(composition: str) -> set[str]:
    return set(_ELEMENT.findall(composition))


def _material_labels(split: str, composition: str) -> set[str]:
    """Held-out labels of a material in a composition, chemsys or elements split."""
    if split == "composition":
        return {composition}
    if split == "chemsys":
        return {"-".join(sorted(_elements(composition)))}
    return _elements(composition)


def excluded(dataset: str, split: str) -> dict[str, str]:
    """Known IDs the canonical split of (dataset, split) drops, mapped to their reason key."""
    out = dict.fromkeys(EMPTY_GRAPH.get(dataset, ()), "empty_graph")
    out |= dict.fromkeys(ELEMENTS_ONLY.get((dataset, split), ()), "elements_only")
    return out


def _check_validated(raw: pd.DataFrame, canon: pd.DataFrame, where: str) -> set[str]:
    """IDs the canonical table drops from `raw`; checks it is a filtered subset in row order."""
    kept = raw[raw["mat_id"].isin(set(canon["mat_id"]))]
    for col in ("mat_id", "set"):
        if kept[col].tolist() != canon[col].tolist():
            raise ValueError(f"{where}: validated split is not the original minus some IDs ({col})")
    return set(raw["mat_id"]) - set(canon["mat_id"])


def _check_summary(summary: Mapping[str, Any], raw: pd.DataFrame, split: str, where: str) -> None:
    params = summary["create_train_validation_test_splits"]
    expected = {"split_type_validation": "index", "split_type_test": MATFOLD_SPLIT[split]}
    for k, v in (expected | FRACTIONS).items():
        if params[k] != v:
            raise ValueError(f"{where}: summary {k} = {params[k]!r}, expected {v!r}")
    sizes = raw["set"].value_counts()
    for s, key in zip(SETS, ("n_train", "n_validation", "n_test"), strict=True):
        n = sizes.get(s, 0)
        if summary[key] != n:
            raise ValueError(f"{where}: summary {key} = {summary[key]}, split has {n}")


def held_out_groups(
    summary: Mapping[str, Any], raw: pd.DataFrame, canon: pd.DataFrame, split: str, where: str
) -> list[str]:
    """Held-out (test-set) labels of one split; see the module docstring for the checks."""
    labels = summary["test_set_labels"]
    raw_test = raw.loc[raw["set"] == "test", "mat_id"]
    test = canon[canon["set"] == "test"]
    if split == "random":
        # MatFold's labels of the `index` split are the row numbers of the materials.
        if sorted(labels) != sorted(raw_test.map(mat_number)):
            raise ValueError(f"{where}: test_set_labels are not the test set's row numbers")
        return test["mat_id"].tolist()
    groups = [str(label) for label in labels]
    if len(set(groups)) != len(groups):
        raise ValueError(f"{where}: duplicate test_set_labels")
    if split not in ("composition", "chemsys", "elements"):
        return groups
    unmatched = set(groups)
    # MatFold's input compositions: the original CSV's (validated mp_e_form rewrites `NaN`, i.e.
    # sodium nitride, as `Na1 N1` / `Na4 N4`).
    original = dict(zip(raw["mat_id"], raw["composition"], strict=True))
    for mat_id in test["mat_id"]:
        comp = original[mat_id]
        own = _material_labels(split, comp)
        if not own & set(groups):
            raise ValueError(f"{where}: test material {mat_id} ({comp}) is in no held-out group")
        unmatched -= own
    if unmatched:
        raise ValueError(f"{where}: held-out groups without a test material: {sorted(unmatched)}")
    return groups


def _lines(items: Iterable[str]) -> bytes:
    return "".join(f"{x}\n" for x in items).encode()


def _excluded_csv(rows: list[tuple[str, str, str, str]]) -> bytes:
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(("dataset", "mat_id", "splits", "reason"))
    w.writerows(rows)
    return text.getvalue().encode()


def build(
    cache: Path,
    out: Path,
    archived: Mapping[tuple[str, str], Mapping[str, bytes]],
    datasets: Iterable[str] = tuple(DATASETS),
) -> dict[Path, bytes]:
    """Check every split of `datasets` and return the files to write (path -> bytes).

    `archived` holds the MatFold files of the `ARCHIVED_MATFOLD` datasets (`archived_matfold`);
    the other datasets' MatFold files are read from `out`. See the module docstring.
    """
    files: dict[Path, bytes] = {}
    dropped: dict[tuple[str, str], list[str]] = {}
    for dataset in datasets:
        for split in SPLITS:
            where = f"{dataset}/{split}"
            folder = out / dataset / split
            raw = splitcsv.read_table(splitcsv.cache_path(cache, dataset, split, validated=False))
            canon = splitcsv.canonical_table(cache, dataset, split)
            drop = _check_validated(raw, canon, where)
            known = excluded(dataset, split) if dataset in splitcsv.VALIDATED else {}
            if drop != set(known):
                raise ValueError(
                    f"{where}: dropped IDs differ from the known ones "
                    f"(unknown {sorted(drop - set(known))}, kept {sorted(set(known) - drop)})"
                )
            for mat_id, reason in known.items():
                dropped.setdefault((dataset, mat_id), []).append(reason)
            if dataset in ARCHIVED_MATFOLD:
                matfold = dict(archived.get((dataset, split), {}))
            else:
                matfold = {
                    name: (folder / name).read_bytes()
                    for name in ("matfold.json", "matfold.summary.json")
                    if (folder / name).is_file()
                }
            if set(matfold) != {"matfold.json", "matfold.summary.json"}:
                raise ValueError(f"{where}: MatFold files missing (have {sorted(matfold)})")
            matfold["matfold.json"] = redact_matfold_json(matfold["matfold.json"])
            summary = json.loads(matfold["matfold.summary.json"])
            _check_summary(summary, raw, split, where)
            for s in SETS:
                files[folder / f"{s}_ids.txt"] = _lines(canon.loc[canon["set"] == s, "mat_id"])
            files.update({folder / name: data for name, data in matfold.items()})
            groups = held_out_groups(summary, raw, canon, split, where)
            files[folder / "held_out_groups.txt"] = _lines(groups)
    rows = []
    for (dataset, mat_id), reasons in sorted(
        dropped.items(), key=lambda kv: (list(DATASETS).index(kv[0][0]), mat_number(kv[0][1]))
    ):
        in_splits = (
            "all"
            if len(reasons) == len(SPLITS)
            else ";".join(s for s in SPLITS if mat_id in excluded(dataset, s))
        )
        rows.append((dataset, mat_id, in_splits, REASONS[reasons[0]]))
    files[out / "excluded_ids.csv"] = _excluded_csv(rows)
    return files


def write_splits(
    archive: Path = splitcsv.DEFAULT_ARCHIVE,
    cache: Path = splitcsv.DEFAULT_CACHE,
    out: Path = DEFAULT_OUT,
) -> list[Path]:
    """Check all splits, then write their files under `out`; return the paths written."""
    files = build(cache, out, archived_matfold(archive))
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_bytes() != data:
            path.write_bytes(data)
    return list(files)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, default=splitcsv.DEFAULT_ARCHIVE)
    parser.add_argument("--cache", type=Path, default=splitcsv.DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    paths = write_splits(args.archive, args.cache, args.out)
    print(f"wrote {len(paths)} files to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
