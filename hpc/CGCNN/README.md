# CGCNN (HPC)

PyTorch Geometric port of the original CGCNN ([txie-93/cgcnn](https://github.com/txie-93/cgcnn), Xie & Grossman,
PRL 2018) for the MatFold OOD splits. Structures are read straight from the split CSV's `structure` column, so
there are no CIF intermediates and the structures always match the split's targets; graphs are cached once per
dataset.

The layers and parameter names are the same as the original `cgcnn/model.py`. `--verify_original <cgcnn repo>`
loads the same weights into the original model and compares outputs on one batch. Locally they agree to
≤ 2e-6 in eval and train mode, and the neighbour lists match the original `CIFData` exactly, padding included.
Settings follow the Matbench entry `CGCNN v2019` (Dunn et al., *npj Comput. Mater.* 6, 138 (2020): Methods and
SI Table S3.1). The architecture also matches the state-dict shapes stored in
[results.json.gz](https://github.com/materialsproject/matbench/tree/main/benchmarks/matbench_v0.1_cgcnnv2019)
(96,641 parameters). Every task uses the same settings:

| | This script (default) | Matbench CGCNN v2019 |
|---|---|---|
| Graph | 12 nearest neighbours within 8 Å; Gaussians 0–8 Å, step 0.2 (41); pad with atom 0 at 9 Å | same (original `CIFData` defaults) |
| Model | 92-d `atom_init.json` → 64, 4 convs, hidden 32, `n_h` 1, mean pool | same |
| Training | MSE on standardized y, SGD lr 0.02, momentum 0.9, no weight decay, lr ×0.1 at epoch 800, batch 128, 1000 epochs | same |
| Selection | best val MAE (checked every epoch); stop after 500 epochs without improvement | same |
| Validation set | the split's ID validation set (10 %) | 25 % of each outer training fold |

Deviations from the original code:
- y is standardized with the full training set; the original uses 500 random training samples.
- Neighbours tied at the 12th distance may be picked in a different order.
- The training loader drops a final batch of exactly one structure, because BatchNorm cannot train on one
  sample (log_gvrh `pointgroup` has such a batch).

Every run writes these files to `results/cgcnn/<dataset>/<split>/seed<seed>/`:
- `metrics.json`: train/val/test MAE, RMSE and R², the full config, graph statistics and versions.
- `history.csv`: per-epoch train MSE, val MAE and lr.
- `preds_{train,val,test}.csv`: `mat_index, n_atoms, y_true, y_pred`, from the best-val checkpoint.
- `best_model.pt`: a state dict that the original `CrystalGraphConvNet` can also load.

`last.pt` is saved every 10 epochs (`--ckpt_every`). A job that hits the time limit resumes from it when
resubmitted. If training had already finished, the restart goes straight to the final evaluation. Timing runs
(`--time_test`) neither read nor write `last.pt`.

The cluster layout mirrors this folder. Copy `scripts/` here to `$ROOT/scripts/` (`$ROOT` = `$CGCNN_ROOT`) and run all
commands from `$ROOT`. Export `CGCNN_ROOT` and `OOD_DIR` (see Data) in every shell that submits jobs; the scripts stop
if either is unset. Replace `<partition>` in the `#SBATCH --partition` line of each
`scripts/*.sbatch` with the cluster's partition.

## Data

The split CSVs are the benchmark's MatFold splits, published in its Zenodo record (DOI to be added on
release; until then, available from the maintainers). Each CSV has `mat_index`, the structure as a pymatgen dict
(`structure`) and the target column; the trainer reads the structures from it.
Export `OOD_DIR` as the folder that holds them:

```
$OOD_DIR/<dataset>/mf.index-val_<split>-test_0.7-0.1-0.2.{train,validation,test}.csv
$OOD_DIR/<dataset>/validated/mf.index-val_<split>-test_0.7-0.1-0.2.{train,validation,test}.csv   # some datasets
```

`<dataset>` is one of `jdft2d phonons perovskites gvrh kvrh mp_gap mp_e_form` and `<split>` one of
`index composition chemsys crystalsys sgnum pointgroup elements periodictablegroups`.
If `$OOD_DIR/<dataset>/validated/` exists (bad IDs removed), the job scripts read every split of that dataset
from it and ignore the top-level CSVs; a split missing there stops the job, it does not fall back.

## Setup on the cluster (once, on a login node)

```bash
export CGCNN_ROOT=<run directory> OOD_DIR=<split CSV directory>
ROOT=$CGCNN_ROOT
mkdir -p "$ROOT" && cd "$ROOT"
cp -r <repo>/hpc/CGCNN/scripts .          # includes atom_init.json from the original repo (MIT)
uv venv --python 3.11 .venv
uv pip install --python .venv torch torch_geometric pymatgen pandas scikit-learn
# if torch.cuda.is_available() is False ("driver too old"; the cluster's GPU driver supports only CUDA <= 12.8):
uv pip install --python .venv --reinstall-package torch --torch-backend=cu128 torch
```

You can reuse the SchNet venv (`ln -s ../SchNet/.venv .venv`), since it has the same packages.
`torch_scatter` and `torch_cluster` are not needed. Tested locally with torch 2.15.0 and torch_geometric 2.8.1 (CPU).

Optional check against the original implementation, using the cgcnn repo cloned once:
```bash
git clone https://github.com/txie-93/cgcnn /tmp/cgcnn_orig
P=$OOD_DIR/jdft2d/mf.index-val_index-test_0.7-0.1-0.2
.venv/bin/python scripts/train_cgcnn.py --train_csv $P.train.csv --val_csv $P.validation.csv \
  --test_csv $P.test.csv --out_dir /tmp/cgcnn_verify --no_cache --verify_original /tmp/cgcnn_orig
```

## Run

```bash
cd "$ROOT"
sbatch scripts/build_graph_cache.sbatch mp_e_form          # optional: build a dataset's graph cache (CPU only)
sbatch scripts/run_cgcnn.sbatch jdft2d index               # one test job; log in logs/
# Timing estimate: train 10 epochs, print projected wall time; writes only timing.json (run not marked done).
sbatch scripts/run_cgcnn.sbatch mp_e_form index 17 --time_test 10
bash scripts/submit_cgcnn.sh --dry-run                     # list the cache jobs and the 56 runs
bash scripts/submit_cgcnn.sh                               # submit, max 8 queued; finished/queued runs are skipped
bash scripts/submit_cgcnn.sh --datasets "jdft2d phonons" --splits "index elements"
```

Run `submit_cgcnn.sh` again after jobs hit their time limit. Unfinished runs (no `metrics.json`) are resubmitted
and resume from `last.pt`. Runs that are still queued or running under the same job name are skipped.

**Graph cache.** Every split contains the whole dataset, so graphs (atomic numbers, edges and distances; the
Gaussian expansion is done on the GPU) are built once per dataset folder. They are stored in
`cache/graphs_cgcnn/<dataset>/graphs.<hash>.r<radius>.k<max_num_nbr>.<pad|nopad>.npz`, keyed by `mat_index`, and
every split and seed loads them.
- Each entry stores a hash of its species, lattice and fractional coordinates (rounded to 1e-6; the mp_*
  composition/chemsys CSVs re-serialise the same structures with last-digit float noise). A job aborts if the
  same `mat_index` has a different structure; delete the cache if the input CSVs change.
- A lock file lets one job build the cache while others wait. The lock is released on exit or `scancel`, and
  treated as stale once its SLURM job has ended.
- The submit script first queues a CPU cache job per dataset. That dataset's GPU jobs depend on it (`afterok`)
  while it is still queued or running. `--no-cache-job` skips this step.
- The submit script waits while the queue is full, so run it inside `tmux` or `screen` (or with `nohup`) on a
  login node that can call `squeue`/`sbatch`.
- `CGCNN_ROOT` (the run directory) and `OOD_DIR` must be exported; the scripts have no default for either.
