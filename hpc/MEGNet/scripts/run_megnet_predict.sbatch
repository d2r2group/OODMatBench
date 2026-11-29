#!/bin/bash
#SBATCH --job-name=megnet_pred
# Replace <partition> with the cluster's partition for this CPU-only job (sbatch does not expand variables here).
#SBATCH --partition=<partition>
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

# MEGNet predictions for one dataset (all 8 splits, CPU only) from the saved models.
# Usage (from $ROOT): sbatch scripts/run_megnet_predict.sbatch DATASET [predict_megnet.py args, e.g. --splits index --force]
#   DATASET: jdft2d phonons perovskites gvrh kvrh mp_gap mp_e_form
# Models are read from ${MEGNET_MODELS:-$ROOT/models}/DATASET (the archived trained models, one folder per dataset).
# Exit code 3 = finished, but some split does not reproduce final_metrics.json (see metrics.json).

set -euo pipefail

DATASET=${1:?"Usage: sbatch scripts/run_megnet_predict.sbatch DATASET [extra args]"}
shift

ROOT=${MEGNET_ROOT:?set MEGNET_ROOT to the run directory}
OOD_DIR=${OOD_DIR:?set OOD_DIR to the split CSV directory (see README, Data)}
MODELS_DIR=${MEGNET_MODELS:-${ROOT}/models}/${DATASET}
cd "$ROOT"

# validated/ (structures without bonds within 5 A removed) is what MEGNet was trained on.
if [ -d "${OOD_DIR}/${DATASET}/validated" ]; then
  DATA_DIR="${OOD_DIR}/${DATASET}/validated"
else
  DATA_DIR="${OOD_DIR}/${DATASET}"
fi
[ -d "$MODELS_DIR" ] || { echo "FATAL: missing models folder: $MODELS_DIR"; exit 2; }

source "${ROOT}/.venv/bin/activate"
mkdir -p logs

echo "MEGNet predict | ${DATASET} | data ${DATA_DIR} | models ${MODELS_DIR}"
echo "Host $(hostname) | job ${SLURM_JOB_ID:-none} | CPUs ${SLURM_CPUS_PER_TASK:-?}"

python scripts/predict_megnet.py \
  --data_dir   "$DATA_DIR" \
  --models_dir "$MODELS_DIR" \
  --out_dir    "results/megnet/${DATASET}" \
  "$@"
