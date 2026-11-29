#!/bin/bash
#SBATCH --job-name=schnet_pbc
# Replace <partition> with the cluster's GPU partition (sbatch does not expand variables here).
#SBATCH --partition=<partition>
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

# Periodic SchNet on one dataset x one split.
# Usage (from $ROOT): sbatch scripts/run_schnet_pbc.sbatch DATASET SPLIT [SEED]
#   DATASET: folder name under $OOD_DIR (jdft2d phonons perovskites gvrh kvrh mp_gap mp_e_form)
#   SPLIT:   index composition chemsys crystalsys sgnum pointgroup elements periodictablegroups
# Extra arguments after SEED are passed through to train_schnet_pbc.py (e.g. --cutoff 5.0).

set -euo pipefail

DATASET=${1:?"Usage: sbatch scripts/run_schnet_pbc.sbatch DATASET SPLIT [SEED] [extra args]"}
SPLIT=${2:?"Usage: sbatch scripts/run_schnet_pbc.sbatch DATASET SPLIT [SEED] [extra args]"}
SEED=${3:-17}
shift $(( $# < 3 ? $# : 3 ))

ROOT=${SCHNET_ROOT:?set SCHNET_ROOT to the run directory}
OOD_DIR=${OOD_DIR:?set OOD_DIR to the split CSV directory (see README, Data)}
cd "$ROOT"

# validated/ (bad IDs removed) takes precedence where it exists.
if [ -d "${OOD_DIR}/${DATASET}/validated" ]; then
  DATA_DIR="${OOD_DIR}/${DATASET}/validated"
else
  DATA_DIR="${OOD_DIR}/${DATASET}"
fi
PREFIX="${DATA_DIR}/mf.index-val_${SPLIT}-test_0.7-0.1-0.2"
OUT_DIR="results/schnet_pbc/${DATASET}/${SPLIT}/seed${SEED}"

for f in "${PREFIX}.train.csv" "${PREFIX}.validation.csv" "${PREFIX}.test.csv"; do
  [ -f "$f" ] || { echo "FATAL: missing input file: $f"; exit 2; }
done

source "${ROOT}/.venv/bin/activate"
mkdir -p "$OUT_DIR" logs

echo "SchNet-PBC | ${DATASET} | ${SPLIT} | seed ${SEED} | data ${DATA_DIR}"
echo "Host $(hostname) | job ${SLURM_JOB_ID:-none} | GPU $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo N/A)"

python scripts/train_schnet_pbc.py \
  --train_csv "${PREFIX}.train.csv" \
  --val_csv   "${PREFIX}.validation.csv" \
  --test_csv  "${PREFIX}.test.csv" \
  --out_dir   "$OUT_DIR" \
  --cache_dir "cache/graphs_pbc/${DATASET}" \
  --seed "$SEED" \
  --y_norm --readout mean \
  "$@"
