#!/bin/bash
#SBATCH --job-name=schnet_cache
# Replace <partition> with the cluster's partition for this CPU-only job (sbatch does not expand variables here).
#SBATCH --partition=<partition>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# Build the periodic-graph cache for one dataset (CPU only). Every split contains the whole
# dataset, so the index split's train/val/test CSVs cover all materials; all splits and
# seeds then load the cache instead of rebuilding graphs.
# Usage (from $ROOT): sbatch scripts/build_graph_cache_pbc.sbatch DATASET [trainer args, e.g. --cutoff 5.0]
# Graph settings (--cutoff, --max_num_neighbors) must match the training runs.

set -euo pipefail

DATASET=${1:?"Usage: sbatch scripts/build_graph_cache_pbc.sbatch DATASET [trainer args]"}
shift

ROOT=${SCHNET_ROOT:?set SCHNET_ROOT to the run directory}
OOD_DIR=${OOD_DIR:?set OOD_DIR to the split CSV directory (see README, Data)}
cd "$ROOT"

if [ -d "${OOD_DIR}/${DATASET}/validated" ]; then
  DATA_DIR="${OOD_DIR}/${DATASET}/validated"
else
  DATA_DIR="${OOD_DIR}/${DATASET}"
fi
PREFIX="${DATA_DIR}/mf.index-val_index-test_0.7-0.1-0.2"

source "${ROOT}/.venv/bin/activate"
mkdir -p logs
echo "Graph cache | ${DATASET} | ${DATA_DIR} | host $(hostname) | job ${SLURM_JOB_ID:-none}"

python scripts/train_schnet_pbc.py \
  --train_csv "${PREFIX}.train.csv" \
  --val_csv   "${PREFIX}.validation.csv" \
  --test_csv  "${PREFIX}.test.csv" \
  --out_dir   "results/schnet_pbc/${DATASET}/_cache_build" \
  --cache_dir "cache/graphs_pbc/${DATASET}" \
  --build_cache_only --device cpu \
  "$@"
