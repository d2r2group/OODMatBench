# MatFold splits of jdft2d, phonons, perovskites, log_gvrh and log_kvrh

The 70/10/20 train/validation/test splits of these five datasets (8 split types each, 40 splits)
were generated with MatFold v1.3.3 from one `MatFold(df, bulk_dict, seed=0)` instance per dataset,
calling `create_train_validation_test_splits("index", <split>, 0.7, 0.1, 0.2, n_test_min=...)` once
per split type in sequence (fraction tolerance 0.05, validation split `index`). The input `df` is
the full dataset in `mat` order with the columns of the split CSVs
(`mat_index, structure, <target>, composition`).

Because the instance is reused, each call continues the seed-0 stream of Python's `random` module
where the previous call (including failed attempts, e.g. of the `n_test_min` search) left it. A
split is therefore defined by MatFold's parameters **plus the word offset** of the seed-0
Mersenne-Twister stream at which its call starts. `calls.json` records that offset and
`n_test_min` for every split; `regenerate.py` reproduces all 40 splits from it exactly.

`MatFold.from_json` alone does not regenerate these splits: it starts a fresh seed-0 instance,
which reproduces only the splits at offset 0 (composition of every dataset). Use `regenerate.py`.

## Files

| File | Purpose |
|---|---|
| `calls.json` | Per dataset and split: MatFold split type, branch (`naive` = MatFold's random-label split, `search` = label-combination search), start `offset`, `n_test_min` used, and all `n_test_min` values that reproduce the split |
| `regenerate.py` | Runs MatFold at each recorded offset, checks train/validation/test IDs against the archived CSVs (exit 1 on any difference), and with `--out` writes MatFold's `matfold.json` and `matfold.summary.json` per split |
| `labels.py` | Writes MatFold's per-material labels (composition, chemsys, sgnum, pointgroup, crystalsys, elements, periodic-table groups) of all 7 datasets to `data/Zenodo/cache/labels/`, the input of `oodmatbench.targets` (`make labels`) |
| `find_calls.py` | Derives `calls.json` from the archived CSVs by emulating MatFold's random draws (`--merge` combines per-dataset outputs) |
| `mt_stream.py` | Replays `random.sample` / `random.shuffle` on the seed-0 word stream |
| `common.py` | Inputs (archived CSVs, MatFold input) and dataset/split names |
| `requirements.txt` | Pinned environment (Python 3.12) |

`n_test_min` only matters in the `search` branch. In the `naive` branch every value 1-10 gives the
same split; `calls.json` records 1 for random/composition/chemsys and 10 otherwise, the values in
the mp_gap and mp_e_form MatFold files.

## Environment

The symmetry labels (sgnum, pointgroup, crystalsys) come from pymatgen's `SpacegroupAnalyzer`
(symprec 0.1), so the pymatgen version matters: with pymatgen >= 2026.3.23, jdft2d `mat404`
(Rb2Pd3S4, P6/mmm) gets point group `6/mmm` instead of `mmm`, which changes the jdft2d pointgroup
split. Use the pinned versions:

```sh
uv venv -p 3.12 .venv-matfold
uv pip install -p .venv-matfold -r scripts/matfold_splits/requirements.txt
```

## Regenerate

Extract the five datasets from the split archive (about 1 GB of the 25 GB unpacked):

```sh
mkdir -p /tmp/ood && tar -xzf data/Zenodo/ood.tar.gz -C /tmp/ood ./jdft2d ./phonons ./perovskites ./gvrh ./kvrh
```

Check all 40 splits and write MatFold's files to `data/splits/<dataset>/<split>/` (run from the
repository root; MatFold's symmetry analysis takes a few minutes for the larger datasets):

```sh
.venv-matfold/bin/python scripts/matfold_splits/regenerate.py /tmp/ood scripts/matfold_splits/calls.json --out data/splits
```

## Per-material labels

`oodmatbench.targets` (`make targets`) writes MatFold's symmetry and element labels of every material to
`data/targets/` and checks them against every split's MatFold summary. The labels come from MatFold itself, in
this environment, for all 7 datasets (mp_gap and mp_e_form included), streamed from the archive (≈2.5 min):

```sh
.venv-matfold/bin/python -W ignore scripts/matfold_splits/labels.py   # = make labels
```

Recompute `calls.json` from the CSVs (minutes per dataset; offsets up to `--max-offset` words):

```sh
for d in jdft2d phonons perovskites gvrh kvrh; do
  .venv-matfold/bin/python scripts/matfold_splits/find_calls.py /tmp/ood $d > /tmp/raw_$d.json
done
.venv-matfold/bin/python scripts/matfold_splits/find_calls.py --merge /tmp/raw_*.json > scripts/matfold_splits/calls.json
```

## How the offsets are found

For populations below 2³², CPython's `random.sample` and `random.shuffle` consume one 32-bit
Mersenne-Twister word per `randbelow` attempt, so any earlier use of `random` shifts a call's start
by a whole number of words. `find_calls.py` scans offsets with an exact Python replay of MatFold's
draws: the naive test-label sample, or the label shuffle followed by MatFold's combination search
(first combination, in `itertools.combinations` order of the shuffled labels, whose materials cover
0.2 ± 0.05 of the dataset), each followed by the validation sample. A split is accepted only if
the emulated train, validation and test sets equal the archived ones; `regenerate.py` then confirms
every accepted call with MatFold itself. Several adjacent offsets can reproduce a split (a rejected
first word does not change the draw); the first is recorded.
