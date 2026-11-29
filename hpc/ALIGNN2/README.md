# ALIGNN 2.0 (HPC)

ALIGNN 2.0 ([Lee et al., arXiv:2609.19487](https://arxiv.org/abs/2609.19487)) on the MatFold OOD splits.
ALIGNN 2.0 is the pure-PyTorch code path of the `alignn` package
([atomgptlab/alignn](https://github.com/atomgptlab/alignn), v2026.11.2), with no DGL dependency. The script does
not reimplement the model. It imports the package's `ALIGNNAtomWisePure` model, `build_pure_torch_graph` graph
builder, line-graph construction, batching and `group_decay` optimizer grouping. On top of these it adds the same
data handling, graph cache, resume logic and outputs as `hpc/CGCNN/` and `hpc/SchNet/`.

Structures are read straight from the split CSV's `structure` column, so there are no POSCAR intermediates and the
structures always match the split's targets.

`--verify_graphs N` checks N cached graphs, plus the line graphs built per batch, against the package's own
`build_pure_torch_graph`. It also checks that batched and single-structure predictions agree. Locally, topology,
features and bond vectors are identical, and batched and single predictions differ by ≤ 1e-6.

Settings follow the Matbench v0.1 ALIGNN entry
([matbench_v0.1_alignn](https://github.com/materialsproject/matbench/tree/main/benchmarks/matbench_v0.1_alignn):
`run.py` and `config_example.json`, alignn 2021.12.27). Every task uses the same settings:

| | This script (default) | Matbench ALIGNN (2021, DGL) |
|---|---|---|
| Graph | 12 nearest neighbours within 8 Å, directed (per source atom); full line graph (three-body cutoff 8 Å); 92-d CGCNN atom features | `k-nearest`, 8 Å, 12 neighbours incl. the whole 12th shell, symmetrised; cutoff enlarged for atoms with < 12 neighbours |
| Model | 4 ALIGNN + 4 gated GCN layers, hidden 256, embedding 64, 80 bond RBFs (0–8 Å), 40 angle-cosine RBFs, mean pool, linear head; **LayerNorm**; 4,026,753 parameters | same layers and sizes; **BatchNorm** |
| Training | MSE on raw targets, AdamW lr 1e-3, weight decay 1e-5 (package `group_decay`: none on biases and conv-layer norms), OneCycle (pct_start 0.3, per batch), batch 32, 500 epochs | same |
| Model used | final epoch (`--select best_val`: best val MAE) | final epoch |
| Validation set | the split's ID validation set (10 %); used for monitoring only | a copy of the first 25 % of the training fold; monitoring only |

The LayerNorm and the graph construction come with ALIGNN 2.0 itself; they are not settings of this script. The
Matbench 2021 code built a symmetrised k-NN shell and enlarged the cutoff when needed. The ALIGNN 2.0 builder keeps
the 12 nearest neighbours per atom within 8 Å, with no symmetrisation and no cutoff extension.
`graph_stats.frac_atoms_lt_k_neighbours` in `metrics.json` reports how many atoms are affected.

`--three_body_cutoff 8` follows the paper's kNN graphs (full line graph). The package's `TrainingConfig` default
would be 3.5 Å. `--loss l1`, `--standardize` and `--select best_val` are available, but they are not the Matbench
settings.

Every run writes these files to `results/alignn2/<dataset>/<split>/seed<seed>/`:
- `metrics.json`: train/val/test MAE, RMSE and R², the full config, graph statistics and versions.
- `history.csv`: per-epoch train loss, val MAE and lr.
- `preds_{train,val,test}.csv`: `mat_index, n_atoms, y_true, y_pred`, from the selected model.
- `model.pt` and `model_config.json`: a state dict and the config for `ALIGNNAtomWisePure`.

`last.pt` is saved every 5 epochs (`--ckpt_every`). A job that hits the time limit resumes from it when
resubmitted. If training had already finished, the restart goes straight to the final evaluation. Timing runs
(`--time_test`) neither read nor write `last.pt`.

The cluster layout mirrors this folder. Copy `scripts/` here to `$ROOT/scripts/` (`$ROOT` = `$ALIGNN2_ROOT`) and run all
commands from `$ROOT`. Export `ALIGNN2_ROOT` and `OOD_DIR` (see Data) in every shell that submits jobs; the scripts stop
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
export ALIGNN2_ROOT=<run directory> OOD_DIR=<split CSV directory>
ROOT=$ALIGNN2_ROOT
mkdir -p "$ROOT" && cd "$ROOT"
cp -r <repo>/hpc/ALIGNN2/scripts .
uv venv --python 3.11 .venv
uv pip install --python .venv alignn==2026.11.2 pymatgen pandas scikit-learn   # pulls torch + jarvis-tools, no DGL
# if torch.cuda.is_available() is False ("driver too old"; the cluster's GPU driver supports only CUDA <= 12.8):
uv pip install --python .venv --reinstall-package torch --torch-backend=cu128 torch
```

Graphs are always built with the package's dense torch neighbour search, even if `matscipy` is installed (the
package uses it by default when present). matscipy finds the same distances but can keep a different atom among
those tied at the 12th distance (5 of 30 jdft2d structures locally), which would make the graphs depend on the
environment.
Pin `alignn==2026.11.2`, because the model and builder come from the package. Tested locally with alignn
2026.11.2, torch 2.15.0 and jarvis-tools 2026.6.12 (CPU).

Optional check of the cached graphs against the package builder (exits after the check):
```bash
P=$OOD_DIR/jdft2d/mf.index-val_index-test_0.7-0.1-0.2
.venv/bin/python scripts/train_alignn2.py --train_csv $P.train.csv --val_csv $P.validation.csv \
  --test_csv $P.test.csv --out_dir /tmp/alignn2_verify --cache_dir cache/graphs_alignn2/jdft2d --verify_graphs 200
```

## Run

```bash
cd "$ROOT"
sbatch scripts/build_graph_cache.sbatch mp_e_form          # optional: build a dataset's graph cache (CPU only)
sbatch scripts/run_alignn2.sbatch jdft2d index             # one test job; log in logs/
# Timing estimate: train 10 epochs, print projected wall time; writes only timing.json (run not marked done).
sbatch scripts/run_alignn2.sbatch mp_e_form index 17 --time_test 10
bash scripts/submit_alignn2.sh --dry-run                   # list the cache jobs and the 56 runs
bash scripts/submit_alignn2.sh                             # submit, max 8 queued; finished/queued runs are skipped
bash scripts/submit_alignn2.sh --datasets "jdft2d phonons" --splits "index elements"
```

Run `submit_alignn2.sh` again after jobs hit their time limit. Unfinished runs (no `metrics.json`) are resubmitted
and resume from `last.pt`. Runs that are still queued or running under the same job name are skipped. Time limits
are 24 h (96 h for mp_gap and mp_e_form). A 500-epoch ALIGNN run on the MP datasets will probably need several
resubmissions, so run `--time_test` first.

**Graph cache.** Every split contains the whole dataset, so atom graphs are built once per dataset folder. Each
graph stores atomic numbers, directed edges and bond vectors `r`. The graphs are stored in
`cache/graphs_alignn2/<dataset>/graphs.<hash>.c<cutoff>.k<max_neighbors>.npz`, keyed by `mat_index`, and every
split and seed loads them. The line graph is about 12× larger than the atom graph, so it is not cached. It is
rebuilt per batch in the DataLoader workers with the package's `_line_graph_edges`, together with the CGCNN
features. A different `--three_body_cutoff` therefore reuses the same cache.
- Each entry stores a hash of its species, lattice and fractional coordinates (rounded to 1e-6; the mp_*
  composition/chemsys CSVs re-serialise the same structures with last-digit float noise). A job aborts if the same `mat_index` has a different structure; delete the cache if the input CSVs change.
- A lock file lets one job build the cache while others wait. The lock is released on exit or `scancel`, and
  treated as stale once its SLURM job has ended.
- The submit script first queues a CPU cache job per dataset. That dataset's GPU jobs depend on it (`afterok`)
  while it is still queued or running. `--no-cache-job` skips this step.
- The submit script waits while the queue is full, so run it inside `tmux` or `screen` (or with `nohup`) on a
  login node that can call `squeue`/`sbatch`.
- `ALIGNN2_ROOT` (the run directory) and `OOD_DIR` must be exported; the scripts have no default for either.
