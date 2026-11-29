# Periodic SchNet (HPC)

PyTorch Geometric SchNet with periodic boundary conditions on the MatFold OOD splits. Settings follow the Matbench reference entry `SchNet (kgcnn v2.1.0)`
([run.py](https://github.com/materialsproject/matbench/blob/main/benchmarks/matbench_v0.1_SchNet_kgcnn_v2.1.0/run.py)):

| | This script (default) | Matbench kgcnn |
|---|---|---|
| Graph | periodic images within 5 Å, no neighbour cap (pymatgen `get_neighbor_list`) | `set_range_periodic`, `max_distance` 5 |
| Model | 4 interactions, 128 units/filters, 25 Gaussians (σ 0.4), mean readout | depth 4, 128 units, 25 bins (σ 0.4), mean pooling; 64-d input embedding, output MLP [128, 64, 1] (not replicated) |
| Training | MAE on standardized y, Adam, 800 epochs, batch 32, lr 5e-4 → 1e-5 linear after epoch 100, final-epoch model; mp_gap: 600 / 64 / 1e-4 | same |

Deviations from the reference: the 128-d input embedding and the missing output MLP (table), and PyG's `CFConv`
multiplies its filters by a cosine cutoff (0.5 (cos(π d / 5 Å) + 1)), which kgcnn v2.1.0 does not.

`--protocol early_stopping` trains with a best-validation checkpoint, ReduceLROnPlateau and early stopping
(patience 50) instead; these are not the Matbench settings. Every run writes `metrics.json`, `history.csv` and `preds_{train,val,test}.csv`
(`mat_index, n_atoms, y_true, y_pred`) to `results/schnet_pbc/<dataset>/<split>/seed<seed>/`.

The cluster layout mirrors this folder: `scripts/` here is copied to `$ROOT/scripts/` (`$ROOT` = `$SCHNET_ROOT`) and
all commands run from `$ROOT`. Export `SCHNET_ROOT` and `OOD_DIR` (see Data) in every shell that submits jobs; the
scripts stop if either is unset. Replace `<partition>` in the `#SBATCH --partition` line of each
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
export SCHNET_ROOT=<run directory> OOD_DIR=<split CSV directory>
ROOT=$SCHNET_ROOT
mkdir -p "$ROOT" && cd "$ROOT"
cp -r <repo>/hpc/SchNet/scripts .          # or git clone the repo and symlink hpc/SchNet/scripts
curl -LsSf https://astral.sh/uv/install.sh | sh    # if uv is not installed yet
uv venv --python 3.11 .venv
uv pip install --python .venv torch torch_geometric pymatgen pandas scikit-learn
```

PyPI `torch` wheels for Linux bundle CUDA. If `torch.cuda.is_available()` is `False` with "NVIDIA driver on your
system is too old" (e.g. the cluster's GPU driver supports only CUDA ≤ 12.8), reinstall a matching build:
`uv pip install --python .venv --reinstall-package torch --torch-backend=cu128 torch`
(or `--index-url https://download.pytorch.org/whl/cu128`; `--reinstall-package` is needed because torch is
already installed).
`torch_scatter`/`torch_cluster` are not needed (neighbour lists come from pymatgen).
Locally tested with torch 2.15.0 + torch_geometric 2.8.1 (CPU).

Quick GPU check: `srun -p <partition> --gres=gpu:1 --pty .venv/bin/python -c "import torch; print(torch.cuda.is_available())"`

## Run

```bash
cd "$ROOT"
sbatch scripts/build_graph_cache_pbc.sbatch mp_e_form      # optional: build a dataset's graph cache (CPU only)
sbatch scripts/run_schnet_pbc.sbatch jdft2d index          # one test job; log in logs/
# Timing estimate: train 10 epochs, print projected wall time; writes only timing.json (run not marked done).
sbatch scripts/run_schnet_pbc.sbatch mp_e_form index 17 --time_test 10
sbatch scripts/run_schnet_pbc.sbatch mp_gap index 17 --time_test 10 --epochs 600 --batch_size 64 --lr 1e-4
bash scripts/submit_schnet_pbc.sh --dry-run                # list the cache jobs and the 56 runs
bash scripts/submit_schnet_pbc.sh                          # submit, max 8 queued; finished runs are skipped
bash scripts/submit_schnet_pbc.sh --datasets "jdft2d phonons" --splits "index elements"
bash scripts/submit_schnet_pbc.sh -- --protocol early_stopping --epochs 500 --lr 1e-4   # args after -- go to the trainer
```

**Graph cache.** Every split contains the whole dataset, so periodic graphs are built once per dataset folder and
stored in `cache/graphs_pbc/<dataset>/graphs.<hash>.c<cutoff>.k<cap>.npz`, keyed by `mat_index`; all splits and seeds
load it. Each entry carries a hash of its species, lattice and fractional coordinates (rounded to 1e-6; the mp_*
composition/chemsys CSVs re-serialise the same structures with last-digit float noise), and a job aborts if the same
`mat_index` has a different structure (delete the cache if the input CSVs change). A lock file lets one job build
while others wait; a lock is released on exit/`scancel` and treated as stale once its SLURM job has ended. The submit script first queues a CPU
job per dataset (`scripts/build_graph_cache_pbc.sbatch <dataset>`) and makes that dataset's GPU jobs depend on it
(`afterok`, while it is still queued/running), so GPUs do not wait on graph building; `--no-cache-job` skips this. A changed `--cutoff` or
`--max_num_neighbors` creates a separate cache file. `--time_test` reports graph time separately from the per-epoch
projection. The submit script waits while the queue is full, so run it inside `tmux`/`screen`
(or with `nohup`) on a login node that can call `squeue`/`sbatch`;
`SCHNET_ROOT` (the run directory) and `OOD_DIR` must be exported; the scripts have no default for either.
