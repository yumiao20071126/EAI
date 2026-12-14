#!/usr/bin/env bash
# exp_ablation: run ablation jobs one after another (one "lane" = one training at a time).
# usage: bash exp/exp_ablation/lane2.sh <lane-name> <job> [<job> ...]
#   jobs: no_dart | no_dr | no_wrist | bc900 | full_ref ; after the given jobs the lane pulls further jobs
#   (one per line) from exp/exp_ablation/queue.txt (flock'ed), so the order can be changed while running.
# Per job: abl_dagger.py (= learn.dagger + complete-collection check) -> final last-iteration checkpoint ->
#   val 200 eps/condition (seeds 50000-50199, results/exp_ablation_val.json) ->
#   test 100 eps/condition ONCE (seeds 100000-100099, results/exp_ablation_test.json).
# Evals of both lanes are serialized with flock (no concurrent appends to the same results file).
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
D=exp/exp_ablation
LANE=$1; shift
mkdir -p $D/logs $D/markers
COMMON="--task lift --n-demos 300 --iterations 4 --rollouts-per-iter 150 --train.epochs 20 --epochs-per-iter 8
 --val-episodes 50 --num-workers 2 --train.num-threads 4 --train.data.decode-threads 2 --train.device auto
 --demo-seed-start 30000 --dagger-seed-base 30000"
BASE="lift, README lift-recipe budget: 300 iter-0 DART demos (sigma 0.02 x U(0.5,1.5)) + 4 DAgger iters x 150 rollouts
 (beta 0.5/0.25/0.125/0.0625, expert relabel, aggregate), BC 20 epochs then 8 epochs/iter warm start; perturb mix
 (odd seeds real(), even nominal); cameras front+right_wrist; default model/aug/aux loss; train seeds: demos 30000-30299,
 DAgger 31000-31149/32000-../33000-../34000-34149; final = LAST-iteration EMA ckpt (no checkpoint selection), n_exec 2."
BASE=$(echo $BASE)

log() { echo "[lane $LANE $(date -u +%H:%M:%S)] $*" | tee -a $D/logs/lanes.log; }

run_job() {
  local job=$1 M ARGS IT DESC
  case $job in
    no_dart)  M=abl_no_dart; IT=4; ARGS="$COMMON --demo-actor expert"
              DESC="Ablation abl_no_dart. ONLY change vs full recipe: iteration-0 demos from the clean expert (--demo-actor expert) instead of DART noise injection. Recipe otherwise: $BASE";;
    no_dr)    M=abl_no_dr; IT=4; ARGS="$COMMON --perturb none"
              DESC="Ablation abl_no_dr. ONLY change vs full recipe: all training data and DAgger rollouts under nominal only (--perturb none), no domain randomization (image augmentation unchanged). Recipe otherwise: $BASE";;
    no_wrist) M=abl_no_wrist; IT=4; ARGS="$COMMON --cameras front"
              DESC="Ablation abl_no_wrist. ONLY change vs full recipe: front camera only (--cameras front), no wrist camera. Recipe otherwise: $BASE";;
    bc900)    M=abl_bc_equal_data; IT=0
              ARGS="--task lift --n-demos 900 --iterations 0 --train.epochs 20 --val-episodes 50 --num-workers 2 --train.num-threads 4 --train.data.decode-threads 2 --train.device auto --demo-seed-start 30000"
              DESC="Ablation abl_bc_equal_data: pure BC, no DAgger, on 900 DART demos (= 300 + 4x150 episodes of the full recipe; seeds 30000-30899, perturb mix, sigma 0.02 x U(0.5,1.5), failed demos dropped), 20 epochs from scratch, cameras front+right_wrist, default model/aug/aux; final = last EMA ckpt, n_exec 2.";;
    full_ref) M=abl_full_ref; IT=4; ARGS="$COMMON"
              DESC="abl_full_ref: full recipe with the same seeds as the ablations. Recipe: $BASE";;
    *) log "unknown job $job"; return 1;;
  esac
  local OUT=$D/$job CK=$D/$job/ckpt/iter$IT/ckpt_last.pt JL=$D/logs/$job.log
  log "START $job ($M)"
  for attempt in 1 2 3 4 5 6; do
    $PY $D/abl_dagger.py $ARGS --out-dir $OUT --results-name exp_ablation_iterval_$job >> $JL 2>&1 && break
    log "$job dagger exited non-zero (attempt $attempt); retrying (resumable) in 60 s"; sleep 60
  done
  if [ ! -f $D/$job/ckpt/iter$IT/DONE ]; then log "FAILED $job: no finished iter$IT checkpoint"; return 1; fi
  log "TRAINED $job -> $CK"
  for c in nominal real_perturb; do
    [ -f $D/markers/val_${job}_$c ] && continue
    flock $D/eval.lock $PY -m learn.evaluate --policy learned --ckpt $CK --task lift --condition $c --seed-start 50000 \
      --num-episodes 200 --num-workers 3 --name exp_ablation_val --method $M \
      --notes "VALIDATION seeds 50000-50199 (not test). $DESC" >> $JL 2>&1 && touch $D/markers/val_${job}_$c
  done
  for c in nominal real_perturb; do
    [ -f $D/markers/test_${job}_$c ] && continue
    date -u > $D/markers/test_${job}_$c.started
    flock $D/eval.lock $PY -m learn.evaluate --policy learned --ckpt $CK --task lift --condition $c --seed-start 100000 \
      --num-episodes 100 --num-workers 3 --name exp_ablation_test --method $M \
      --notes "TEST seeds 100000-100099, evaluated once. $DESC" >> $JL 2>&1 && touch $D/markers/test_${job}_$c
  done
  log "DONE $job: $(grep -h '\[eval\] '$M' ' $JL | tail -4 | tr '\n' ' ')"
}

for job in "$@"; do run_job $job; done
while true; do
  job=$(flock $D/queue.lock bash -c "j=\$(head -n1 $D/queue.txt 2>/dev/null); [ -n \"\$j\" ] && sed -i 1d $D/queue.txt; echo \$j")
  [ -z "$job" ] && break
  run_job $job
done
log "lane finished"
