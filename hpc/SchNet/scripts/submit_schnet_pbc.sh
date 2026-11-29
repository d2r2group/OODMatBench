#!/bin/bash
# Throttled submission of periodic SchNet: datasets x splits x seeds.
# Runs whose metrics.json exists are skipped unless --force.
# Per dataset with pending runs, a CPU job first builds/verifies the dataset-level graph
# cache; that dataset's GPU jobs depend on it (afterok) while it is still queued/running,
# so no GPU waits on graph building.
#
# Usage (from anywhere):
#   bash scripts/submit_schnet_pbc.sh --dry-run
#   bash scripts/submit_schnet_pbc.sh
#   bash scripts/submit_schnet_pbc.sh --datasets "jdft2d phonons" --splits "index elements"
#   bash scripts/submit_schnet_pbc.sh --seeds "17 18" --max-queue 4
#   bash scripts/submit_schnet_pbc.sh --no-cache-job     # GPU jobs build/wait on the cache themselves
#   bash scripts/submit_schnet_pbc.sh -- --cutoff 5.0      # args after -- go to the trainer

set -uo pipefail

ROOT=${SCHNET_ROOT:?set SCHNET_ROOT to the run directory}
cd "$ROOT"

SEEDS="17"
MAX_QUEUE=8
DRY_RUN=false
FORCE=false
CACHE_JOB=true
DATASETS="jdft2d phonons perovskites gvrh kvrh mp_gap mp_e_form"   # small -> large
SPLITS="index composition chemsys crystalsys sgnum pointgroup elements periodictablegroups"
EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --seeds)     SEEDS="$2"; shift ;;
    --datasets)  DATASETS="$2"; shift ;;
    --splits)    SPLITS="$2"; shift ;;
    --max-queue) MAX_QUEUE="$2"; shift ;;
    --dry-run)   DRY_RUN=true ;;
    --force)     FORCE=true ;;
    --no-cache-job) CACHE_JOB=false ;;
    --)          shift; EXTRA=("$@"); break ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
  shift
done

mkdir -p logs
submitted=0; skipped=0

throttle () {
  while [ "$(squeue -u "$USER" -h | wc -l)" -ge "$MAX_QUEUE" ]; do sleep 120; done
}

for ds in $DATASETS; do
  # Matbench kgcnn SchNet settings: mp_gap 600 epochs / batch 64 / lr 1e-4,
  # all other tasks 800 / 32 / 5e-4 (trainer defaults). The MP datasets
  # (~100k structures) need more memory and time.
  case "$ds" in
    mp_gap)    TIME="96:00:00"; MEM="128G"; DS_ARGS=(--epochs 600 --batch_size 64 --lr 1e-4) ;;
    mp_e_form) TIME="96:00:00"; MEM="128G"; DS_ARGS=() ;;
    *)         TIME="24:00:00"; MEM="64G";  DS_ARGS=() ;;
  esac

  PENDING=()
  for sp in $SPLITS; do
    for seed in $SEEDS; do
      if [ -f "results/schnet_pbc/${ds}/${sp}/seed${seed}/metrics.json" ] && ! $FORCE; then
        skipped=$((skipped + 1))
      else
        PENDING+=("${sp}:${seed}")
      fi
    done
  done
  [ ${#PENDING[@]} -eq 0 ] && continue

  CJ=""
  if $CACHE_JOB; then
    if $DRY_RUN; then
      echo "[DRY] cache | $ds | mem $MEM ${EXTRA[*]:-}"
    else
      throttle
      CJ=$(sbatch --parsable --job-name="schcache_${ds}" --mem="$MEM" \
             scripts/build_graph_cache_pbc.sbatch "$ds" ${EXTRA[@]+"${EXTRA[@]}"}) || CJ=""
      CJ=${CJ%%;*}                                   # --parsable may append ";cluster"
      if [ -n "$CJ" ]; then echo "cache job $CJ for $ds"
      else echo "WARNING: cache job submission failed for $ds; GPU jobs will build the cache"; fi
    fi
  fi

  for job in "${PENDING[@]}"; do
    sp=${job%%:*}; seed=${job##*:}
    if $DRY_RUN; then
      echo "[DRY] $ds | $sp | seed $seed | time $TIME mem $MEM ${DS_ARGS[*]:-} ${EXTRA[*]:-}"
      submitted=$((submitted + 1)); continue
    fi
    throttle
    # Depend on the cache job only while it is still queued/running: a finished job may have
    # been purged (sbatch would reject the dependency), and if it failed the GPU job builds
    # the cache itself under the lock.
    DEP=()
    if [ -n "$CJ" ] && [ -n "$(squeue -h -j "$CJ" 2>/dev/null)" ]; then
      DEP=(--dependency="afterok:${CJ}" --kill-on-invalid-dep=yes)
    fi
    sbatch --job-name="schpbc_${ds}_${sp}_s${seed}" --time="$TIME" --mem="$MEM" ${DEP[@]+"${DEP[@]}"} \
      scripts/run_schnet_pbc.sbatch "$ds" "$sp" "$seed" \
      ${DS_ARGS[@]+"${DS_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"}
    submitted=$((submitted + 1))
    sleep 1
  done
done

echo "Submitted: $submitted  Skipped (done): $skipped  |  Monitor: squeue -u \$USER ; logs/"
