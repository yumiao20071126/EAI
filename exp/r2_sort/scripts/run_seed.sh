#!/usr/bin/env bash
# r2_sort: one training run of the pre-registered recipe (exp/r2_sort/RECIPE.md) + its confirmatory evals.
#   bash exp/r2_sort/scripts/run_seed.sh 0     # seed-0 run  -> bc_v2 (iter0), bc_dagger_v2 (iter6)
#   bash exp/r2_sort/scripts/run_seed.sh 1     # seed-1 run  -> bc_dagger_v2_seed1 (iter6); waits until the seed-0
#                                              #   run's raw data is deleted (3 GB disk budget)
# Infrastructure only (not part of the recipe): env-worker lock, retries of a crashed phase (resumable), data deletion.
set -u
S=$1
PROJ=/home/qhhu/yushi/proj
PY=$PROJ/.venv/bin/python
R2=$PROJ/exp/r2_sort
LOCK=$R2/workers.lock
OUT=exp/r2_sort/seed$S
export MUJOCO_GL=egl
cd $PROJ
ts() { date -u +%H:%M:%S; }
log() { echo "[run_seed $S $(ts)] $*"; }

if [ "$S" = 0 ]; then TSEED=0; DEMO=25000; P1=25000; P2=22500
elif [ "$S" = 1 ]; then TSEED=1; DEMO=29000; P1=25200; P2=22750
else echo "seed must be 0 or 1"; exit 2; fi

COMMON=(--task sort --out-dir $OUT --num-workers 6
  --n-demos 400 --demo-actor dart --expert-variant v1 --demo-seed-start $DEMO
  --noise-std 0.02 --noise-corr 0.0 --noise-scale-range 0.5 1.5 --perturb mix --jpeg-quality 80
  --iterations 6 --rollouts-per-iter 150 --epochs-per-iter 8 --iter-max-steps 4000 --warm-start
  --train.epochs 12 --train.aux-weight 0.1 --train.default-n-exec 2 --train.seed $TSEED
  --train.device auto --train.num-threads 8
  --val-seed-start 50000 --val-episodes 100 --val-conditions nominal real_perturb --results-name r2_sort_val)
PH1=(--dagger-seed-base $P1 --beta0 0.5 --beta-decay 0.5 --start-iter 0 --stop-iter 2)   # iter1 beta 0.5, iter2 0.25
PH2=(--dagger-seed-base $P2 --beta0 0.0 --beta-decay 0.5 --start-iter 3 --stop-iter 6)   # iters 3-6 beta 0

if [ "$S" = 1 ]; then
  log "waiting for markers/seed0_data_deleted (disk budget)"
  while [ ! -f $R2/markers/seed0_data_deleted ]; do sleep 20; done
  log "seed-0 data deleted -> starting"
fi

run_phase() {  # name, args...  (resumable: re-running skips finished episodes / trainings)
  local name=$1; shift
  for attempt in 1 2 3; do
    log "phase $name attempt $attempt: $PY exp/r2_sort/scripts/locked_dagger.py $*"
    $PY exp/r2_sort/scripts/locked_dagger.py "$@" && { log "phase $name done"; return 0; }
    log "phase $name FAILED (exit $?); retrying in 30 s"
    sleep 30
  done
  log "phase $name failed 3 times -> abort"; exit 1
}

run_phase p1 "${COMMON[@]}" "${PH1[@]}"
cp $OUT/dagger_config.json $OUT/dagger_config_phase1.json
run_phase p2 "${COMMON[@]}" "${PH2[@]}"
cp $OUT/dagger_config.json $OUT/dagger_config_phase2.json

# ---- raw data no longer needed (final model = iter6, trained): keep collect summaries, delete episodes
if [ -f $OUT/ckpt/iter6/DONE ] && [ -f $OUT/ckpt/iter6/ckpt_last.pt ]; then
  mkdir -p $OUT/collect_summaries
  for d in $OUT/data/iter*; do cp $d/collect_summary.json $OUT/collect_summaries/$(basename $d).json; done
  du -sm $OUT/data > $OUT/collect_summaries/data_size_mb_before_delete.txt
  rm -rf $OUT/data
  log "deleted raw episode data of $OUT ($(cat $OUT/collect_summaries/data_size_mb_before_delete.txt))"
  touch $R2/markers/seed${S}_data_deleted
else
  log "iter6 checkpoint missing -> NOT deleting data, NOT evaluating"; exit 1
fi
sha256sum $OUT/ckpt/iter0/ckpt_last.pt $OUT/ckpt/iter6/ckpt_last.pt > $OUT/ckpt_sha256.txt
touch $R2/markers/seed${S}_final

# ---- confirmatory evals: seeds 100100-100199, each (method, condition) exactly once
confirm() {  # method ckpt cond
  local M=$1 CK=$2 C=$3
  local MK=$R2/markers/confirm_${M}_${C}
  if [ -e $MK.started ]; then log "confirm $M $C already started earlier -> never re-run automatically"; return; fi
  local NOTES="CONFIRMATORY test seeds 100100-100199 (round-2 pre-registration), evaluated once per condition. Round-2 fixed recipe exp/r2_sort/RECIPE.md (teacher v1: the teacher_v2 report did not recommend v2), training seed $TSEED, final model fixed in advance (no checkpoint selection), n_exec 2 (ckpt default), CPU inference 1 torch thread/worker, env 96x128 native, cameras front+left_wrist+right_wrist. Evaluator: learn.evaluate run through exp/confirm_eval/tools/run_learned.py (round-1 code snapshot; learned-policy path identical to the shared tree) with arm-proximity side files in exp/r2_sort/prox/${M}_sort_${C}/."
  touch $MK.started
  log "confirm $M $C start"
  flock $LOCK env PROX_DIR=$R2/prox/${M}_sort_${C} $PY exp/confirm_eval/tools/run_learned.py --policy learned \
    --ckpt $PROJ/$CK --task sort --condition $C --seed-start 100100 --num-episodes 100 --num-workers 6 \
    --out-json $PROJ/results/r2_sort_confirm.json --method $M --notes "$NOTES" \
    > $R2/logs/confirm_${M}_${C}.log 2>&1
  local rc=$?
  log "confirm $M $C exit $rc: $(grep -E '^\[eval\] .*avg_steps_success' $R2/logs/confirm_${M}_${C}.log | tail -1)"
  [ $rc = 0 ] && touch $MK.done
}
if [ "$S" = 0 ]; then
  for C in nominal real_perturb hard_perturb; do confirm bc_dagger_v2 $OUT/ckpt/iter6/ckpt_last.pt $C; done
  for C in nominal real_perturb hard_perturb; do confirm bc_v2 $OUT/ckpt/iter0/ckpt_last.pt $C; done
else
  NOW=$(date -u +%H%M)
  if [ "$NOW" \> "0058" ] && [ "$NOW" \< "1200" ]; then
    log "seed-1 run final only at $NOW UTC (> 00:58): all 3 confirmatory cells skipped (deadline 01:15)"
  else
    for C in nominal real_perturb hard_perturb; do confirm bc_dagger_v2_seed1 $OUT/ckpt/iter6/ckpt_last.pt $C; done
  fi
fi
log "ALL DONE"
