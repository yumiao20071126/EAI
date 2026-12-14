#!/usr/bin/env bash
# exp_ablation, OPTIONAL training-seed replicate 2 of the STACK full_ref and bc900 runs (generated from lane_stack.sh by sed: seeds 35000+, --train.seed 1, method suffix _rep2, results exp_ablation_rep2_{val,test}.json).
# --task stack, i.e. the learn/README stack recipe budget: 300 DART demos + 4 DAgger iters x 150 rollouts, 20 epochs + 8 per
# iteration, cameras front+right_wrist, last-iteration checkpoint (no selection). Training seeds (my range, task stack):
# demos 30000-30299 (bc900: 30000-30899), DAgger iteration i: 30000 + 1000*i + [0,150). --train.seed 0.
# Canonical method strings, task=stack, results/exp_ablation_val.json and results/exp_ablation_test.json (task field differs).
# usage: bash exp/exp_ablation/lane_stack.sh <lane-name> <job> [<job> ...]; then pulls jobs from exp/exp_ablation/queue_stack_rep2.txt
#   jobs: stack_full_ref | stack_bc900 | stack_no_wrist | stack_no_dr | stack_no_dart
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
D=exp/exp_ablation
LANE=$1; shift
mkdir -p $D/logs $D/markers
COMMON="--task stack --n-demos 300 --iterations 4 --rollouts-per-iter 150 --train.epochs 20 --epochs-per-iter 8
 --val-episodes 50 --num-workers 2 --train.num-threads 4 --train.data.decode-threads 2 --train.device auto
 --demo-seed-start 35000 --dagger-seed-base 35000 --train.seed 1"
BASE="stack, README stack-recipe budget: 300 iter-0 DART demos (sigma 0.02 x U(0.5,1.5)) + 4 DAgger iters x 150 rollouts
 (beta 0.5/0.25/0.125/0.0625, expert relabel, aggregate), BC 20 epochs then 8 epochs/iter warm start; perturb mix
 (odd seeds real(), even nominal); cameras front+right_wrist; default model/aug/aux loss; train seeds (stack): demos
 35000-35299, DAgger 36000-36149/37000-../38000-../39000-39149, --train.seed 1 (REPLICATE 2); final = LAST-iteration EMA ckpt (no checkpoint
 selection), n_exec 2."
BASE=$(echo $BASE)

log() { echo "[lane $LANE $(date -u +%H:%M:%S)] $*" | tee -a $D/logs/lanes.log; }

run_job() {
  local job=$1 M ARGS IT DESC
  case $job in
    stack_no_dart)  M=abl_no_dart; IT=4; ARGS="$COMMON --demo-actor expert"
              DESC="Stack ablation abl_no_dart. ONLY change vs full recipe: iteration-0 demos from the clean expert (--demo-actor expert) instead of DART. Recipe otherwise: $BASE";;
    stack_no_dr)    M=abl_no_dr; IT=4; ARGS="$COMMON --perturb none"
              DESC="Stack ablation abl_no_dr. ONLY change vs full recipe: all training data and DAgger rollouts under nominal only (--perturb none), no domain randomization (image augmentation unchanged). Recipe otherwise: $BASE";;
    stack_no_wrist) M=abl_no_wrist; IT=4; ARGS="$COMMON --cameras front"
              DESC="Stack ablation abl_no_wrist. ONLY change vs full recipe: front camera only (--cameras front). Recipe otherwise: $BASE";;
    rep2_stack_bc900)    M=abl_bc_equal_data_rep2; IT=0
              ARGS="--task stack --n-demos 900 --iterations 0 --train.epochs 20 --val-episodes 50 --num-workers 2 --train.num-threads 4 --train.data.decode-threads 2 --train.device auto --demo-seed-start 35000 --train.seed 1"
              DESC="Stack ablation abl_bc_equal_data: pure BC, no DAgger, on 900 DART demos (= 300 + 4x150 episodes of the full recipe; seeds 35000-35899, --train.seed 1, REPLICATE 2, perturb mix, sigma 0.02 x U(0.5,1.5), failed demos dropped), 20 epochs from scratch, cameras front+right_wrist, default model/aug/aux; final = last EMA ckpt, n_exec 2.";;
    rep2_stack_full_ref) M=abl_full_ref_rep2; IT=4; ARGS="$COMMON"
              DESC="Training-seed replicate 2 of stack abl_full_ref (README stack recipe). Recipe: $BASE";;
    *) log "unknown job $job"; return 1;;
  esac
  local OUT=$D/$job CK=$D/$job/ckpt/iter$IT/ckpt_last.pt JL=$D/logs/$job.log
  log "START $job ($M, stack)"
  for attempt in 1 2 3 4 5 6; do
    $PY $D/abl_dagger.py $ARGS --out-dir $OUT --results-name exp_ablation_iterval_$job >> $JL 2>&1 && break
    log "$job dagger exited non-zero (attempt $attempt); retrying (resumable) in 60 s"; sleep 60
  done
  if [ ! -f $D/$job/ckpt/iter$IT/DONE ]; then log "FAILED $job: no finished iter$IT checkpoint"; return 1; fi
  log "TRAINED $job -> $CK"
  for c in nominal real_perturb; do
    [ -f $D/markers/val_${job}_$c ] && continue
    flock $D/eval.lock $PY -m learn.evaluate --policy learned --ckpt $CK --task stack --condition $c --seed-start 50000 \
      --num-episodes 200 --num-workers 3 --name exp_ablation_rep2_val --method $M \
      --notes "VALIDATION seeds 50000-50199 (not test). $DESC" >> $JL 2>&1 && touch $D/markers/val_${job}_$c
  done
  for c in nominal real_perturb; do
    [ -f $D/markers/test_${job}_$c ] && continue
    date -u > $D/markers/test_${job}_$c.started
    flock $D/eval.lock $PY -m learn.evaluate --policy learned --ckpt $CK --task stack --condition $c --seed-start 100000 \
      --num-episodes 100 --num-workers 3 --name exp_ablation_rep2_test --method $M \
      --notes "TEST seeds 100000-100099, evaluated once. $DESC" >> $JL 2>&1 && touch $D/markers/test_${job}_$c
  done
  log "DONE $job: $(grep -h '\[eval\] '$M' stack' $JL | tail -4 | tr '\n' ' ')"
  if [ -f $D/markers/test_${job}_nominal ] && [ -f $D/markers/test_${job}_real_perturb ]; then
    rm -rf $D/$job/data && log "deleted $job/data (final model evaluated)"
  fi
}

for job in "$@"; do run_job $job; done
while true; do
  # no new stack training after the cutoff: its final test eval would land after the 20:30 UTC deadline
  if [ "$(date -u +%H%M)" -ge "${STACK_CUTOFF:-1930}" ]; then log "cutoff ${STACK_CUTOFF:-1930} UTC reached, not starting further stack jobs"; break; fi
  job=$(flock $D/queue_stack_rep2.lock bash -c "j=\$(head -n1 $D/queue_stack_rep2.txt 2>/dev/null); [ -n \"\$j\" ] && sed -i 1d $D/queue_stack_rep2.txt; echo \$j")
  [ -z "$job" ] && break
  run_job $job
done
log "lane finished"
