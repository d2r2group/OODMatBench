#!/bin/bash
# Submit one MEGNet prediction job per dataset; datasets whose 8 splits all have metrics.json are skipped.
#
# Usage (from anywhere):
#   bash scripts/submit_megnet_predict.sh --dry-run
#   bash scripts/submit_megnet_predict.sh
#   bash scripts/submit_megnet_predict.sh --datasets "jdft2d phonons"
#   bash scripts/submit_megnet_predict.sh -- --force        # args after -- go to predict_megnet.py

set -uo pipefail

ROOT=${MEGNET_ROOT:?set MEGNET_ROOT to the run directory}
cd "$ROOT"

DRY_RUN=false
DATASETS="jdft2d phonons perovskites gvrh kvrh mp_gap mp_e_form"
SPLITS="index composition chemsys crystalsys sgnum pointgroup elements periodictablegroups"
EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --datasets) DATASETS="$2"; shift ;;
    --dry-run)  DRY_RUN=true ;;
    --)         shift; EXTRA=("$@"); break ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
  shift
done

FORCE=false
for a in ${EXTRA[@]+"${EXTRA[@]}"}; do [ "$a" = "--force" ] && FORCE=true; done

mkdir -p logs
for ds in $DATASETS; do
  done_n=0
  for sp in $SPLITS; do [ -f "results/megnet/${ds}/${sp}/metrics.json" ] && done_n=$((done_n + 1)); done
  if [ "$done_n" -eq 8 ] && ! $FORCE; then echo "skip $ds (8/8 done)"; continue; fi

  # ~100k-structure MP datasets: more memory for the graphs, more time.
  case "$ds" in
    mp_gap|mp_e_form) TIME="08:00:00"; MEM="64G" ;;
    *)                TIME="04:00:00"; MEM="32G" ;;
  esac
  if $DRY_RUN; then
    echo "[DRY] $ds | $done_n/8 done | time $TIME mem $MEM ${EXTRA[*]:-}"
  else
    sbatch --job-name="megpred_${ds}" --time="$TIME" --mem="$MEM" \
      scripts/run_megnet_predict.sbatch "$ds" ${EXTRA[@]+"${EXTRA[@]}"}
  fi
done
echo "Monitor: squeue -u \$USER ; logs/megpred_*"
