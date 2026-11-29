# MEGNet predictions (HPC)

The MEGNet training runs saved only the trained models (archived as `megnet/outputs/<dataset>/*_trained_model.hdf5` + `.hdf5.json`)
and `*_final_metrics.json`. `predict_megnet.py` reloads each model and predicts every row of its `validated/` split
CSVs (CSV order), writing `preds_{train,val,test}.csv` (`mat_index, n_atoms, y_true, y_pred`) and `metrics.json` to
`results/megnet/<dataset>/<split>/`. megnet 1.3.2 saves the final-epoch model (its best-val-MAE checkpoint goes to
`callback/` and is never restored), the same model that produced `final_metrics.json`. The recomputed metrics must
therefore match: `metrics.json` stores both, the diffs and `metrics_match`, and the job exits with code 3 if any split
fails to match. One CPU job per dataset builds each material's graph once (megnet's own `CrystalGraph`, 5 Å) and
reuses it for all 8 split models; a `mat_index` whose structure differs between split files (beyond float noise:
species, lattice and fractional coordinates compared to 1e-6) aborts the job. A material whose graph fails gets an
empty `y_pred` and `n_atoms = -1`, is listed under `failed_graphs` in `metrics.json`, and makes the split a mismatch. On the original (non-validated) gvrh CSVs, 4 structures have no bonds within 5 Å,
so MEGNet must have been trained on `validated/`.

The cluster layout mirrors this folder: `scripts/` here is copied to `$ROOT/scripts/` (`$ROOT` = `$MEGNET_ROOT`) and
all commands run from `$ROOT`. Export `MEGNET_ROOT` and `OOD_DIR` (see Data) in every shell that submits jobs; the
scripts stop if either is unset. Replace `<partition>` in the `#SBATCH --partition` line of each
`scripts/*.sbatch` with the cluster's partition.

## Data

The split CSVs are the benchmark's MatFold splits, published in its Zenodo record (DOI to be added on
release; until then, available from the maintainers). Each CSV has `mat_index`, the structure as a pymatgen dict
(`structure`) and the target column; `predict_megnet.py` reads the structures and targets from it.
Export `OOD_DIR` as the folder that holds them:

```
$OOD_DIR/<dataset>/mf.index-val_<split>-test_0.7-0.1-0.2.{train,validation,test}.csv
$OOD_DIR/<dataset>/validated/mf.index-val_<split>-test_0.7-0.1-0.2.{train,validation,test}.csv   # some datasets
```

`<dataset>` is one of `jdft2d phonons perovskites gvrh kvrh mp_gap mp_e_form` and `<split>` one of
`index composition chemsys crystalsys sgnum pointgroup elements periodictablegroups`.
If `$OOD_DIR/<dataset>/validated/` exists, `run_megnet_predict.sbatch` reads every split of that dataset from it
and ignores the top-level CSVs; a split missing there stops the job, it does not fall back.

## Setup on the cluster (once, on a login node)

```bash
export MEGNET_ROOT=<run directory> OOD_DIR=<split CSV directory>
ROOT=$MEGNET_ROOT
mkdir -p "$ROOT/models" && cd "$ROOT"
cp -r <repo>/hpc/MEGNet/scripts .
# models: put the archived trained MEGNet models into models/<dataset>/, one folder per dataset with the
# *_trained_model.hdf5, *_trained_model.hdf5.json and *_final_metrics.json files of all 8 splits
uv venv --python 3.11 .venv
uv pip install --python .venv tensorflow==2.13.1 megnet==1.3.2 pymatgen==2023.9.25 monty==2023.9.25 "pandas<2.2" scikit-learn
```

These are the versions the models were trained with (TF 2.13 / megnet 1.3.2, from the training log and model JSON);
newer pymatgen needs numpy ≥ 1.25, which TF 2.13 does not support. `MEGNET_MODELS` points to another models
folder.

## Run

```bash
cd "$ROOT"
sbatch scripts/run_megnet_predict.sbatch jdft2d               # test: ~1 min; log in logs/
bash scripts/submit_megnet_predict.sh --dry-run
bash scripts/submit_megnet_predict.sh                         # one job per dataset; finished datasets skipped
bash scripts/submit_megnet_predict.sh --datasets gvrh -- --splits chemsys --force
grep -h -E "OK|MISMATCH" logs/megpred_*.out                   # one line per split
```

Locally (macOS, same pins) jdft2d `index`/`elements` and gvrh `chemsys` reproduce `final_metrics.json` to ≤3e-7
relative in MSE/MAE. gvrh's 11k materials take ~20 s with 8 workers and 1.35 GB peak memory.
