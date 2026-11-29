#!/bin/bash
# Throttled submission of ALIGNN 2.0 (pure-torch alignn package): datasets x splits x seeds.
# Runs whose metrics.json exists are skipped unless --force; runs with a job of the same name
# already in the queue are skipped too. An unfinished run (time limit) resumes from its
# last.pt when this script is run again.
# Per dataset with pending runs, a CPU job first builds/verifies the dataset-level graph
# cache; that dataset's GPU jobs depend on it (afterok) while it is still queued/running,
# so no GPU waits on graph building.
#
# Usage (from anywhere):
#   bash scripts/submit_alignn2.sh --dry-run
#   bash scripts/submit_alignn2.sh
#   bash scripts/submit_alignn2.sh --datasets "jdft2d phonons" --splits "index elements"
#   bash scripts/submit_alignn2.sh --seeds "17 18" --max-queue 4
#   bash scripts/submit_alignn2.sh --no-cache-job     # GPU jobs build/wait on the cache themselves
#   bash scripts/submit_alignn2.sh -- --select best_val   # args after -- go to the trainer

set -uo pipefail

ROOT=${ALIGNN2_ROOT:?set ALIGNN2_ROOT to the run directory}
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
submitted=0; skipped=0; queued=0

throttle () {
  while [ "$(squeue -u "$USER" -h | wc -l)" -ge "$MAX_QUEUE" ]; do sleep 120; done
}

in_queue () {   # job name already queued/running?
  [ -n "$(squeue -u "$USER" -h -n "$1" 2>/dev/null)" ]
}

for ds in $DATASETS; do
  # Matbench ALIGNN uses identical hyperparameters for every regression task (trainer defaults); only the
  # resources differ. The MP datasets (~100k structures) need more memory and time; a run that
  # hits the limit resumes from last.pt on resubmission.
  case "$ds" in
    mp_gap|mp_e_form) TIME="96:00:00"; MEM="128G" ;;
    *)                TIME="24:00:00"; MEM="64G" ;;
  esac

  PENDING=()
  for sp in $SPLITS; do
    for seed in $SEEDS; do
      name="alignn2_${ds}_${sp}_s${seed}"
      if [ -f "results/alignn2/${ds}/${sp}/seed${seed}/metrics.json" ] && ! $FORCE; then
        skipped=$((skipped + 1))
      elif ! $DRY_RUN && in_queue "$name"; then
        queued=$((queued + 1))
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
      CJ=$(sbatch --parsable --job-name="a2cache_${ds}" --mem="$MEM" \
             scripts/build_graph_cache.sbatch "$ds" ${EXTRA[@]+"${EXTRA[@]}"}) || CJ=""
      CJ=${CJ%%;*}                                   # --parsable may append ";cluster"
      if [ -n "$CJ" ]; then echo "cache job $CJ for $ds"
      else echo "WARNING: cache job submission failed for $ds; GPU jobs will build the cache"; fi
    fi
  fi

  for job in "${PENDING[@]}"; do
    sp=${job%%:*}; seed=${job##*:}
    if $DRY_RUN; then
      echo "[DRY] $ds | $sp | seed $seed | time $TIME mem $MEM ${EXTRA[*]:-}"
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
    sbatch --job-name="alignn2_${ds}_${sp}_s${seed}" --time="$TIME" --mem="$MEM" ${DEP[@]+"${DEP[@]}"} \
      scripts/run_alignn2.sbatch "$ds" "$sp" "$seed" ${EXTRA[@]+"${EXTRA[@]}"}
    submitted=$((submitted + 1))
    sleep 1
  done
done

echo "Submitted: $submitted  Skipped (done): $skipped  Already queued: $queued  |  Monitor: squeue -u \$USER ; logs/"
