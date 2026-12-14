#!/usr/bin/env bash
# exp_ablation, OPTIONAL training-seed replicates ("rep2") of the lift ablations: identical recipe/commands as lane.sh,
# but independent training seeds: demos 35000-35299 (bc900: 35000-35899), DAgger iteration i: 35000 + 1000*i + [0,150)
# (36000.., 37000.., 38000.., 39000-39149), network/data-order seed --train.seed 1 (primary runs: 0).
# Method strings get a "_rep2" suffix and go to separate results files (results/exp_ablation_rep2_{val,test}.json), so the
# report builder never mixes them with the primary (canonical) records.
# usage: bash exp/exp_ablation/lane3.sh <lane-name> <job> [<job> ...]; then pulls jobs from exp/exp_ablation/queue3.txt
#   jobs: rep2_no_wrist | rep2_no_dr | rep2_full_ref | rep2_no_dart | rep2_bc900
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
D=exp/exp_ablation
LANE=$1; shift
mkdir -p $D/logs $D/markers
COMMON="--task lift --n-demos 300 --iterations 4 --rollouts-per-iter 150 --train.epochs 20 --epochs-per-iter 8
 --val-episodes 50 --num-workers 2 --train.num-threads 4 --train.data.decode-threads 2 --train.device auto
 --demo-seed-start 35000 --dagger-seed-base 35000 --train.seed 1"
BASE="lift, README lift-recipe budget: 300 iter-0 DART demos (sigma 0.02 x U(0.5,1.5)) + 4 DAgger iters x 150 rollouts
 (beta 0.5/0.25/0.125/0.0625, expert relabel, aggregate), BC 20 epochs then 8 epochs/iter warm start; perturb mix
 (odd seeds real(), even nominal); cameras front+right_wrist; default model/aug/aux loss; REPLICATE 2 train seeds: demos
 35000-35299, DAgger 36000-36149/37000-../38000-../39000-39149, --train.seed 1; final = LAST-iteration EMA ckpt (no
 checkpoint selection), n_exec 2."
BASE=$(echo $BASE)

log() { echo "[lane $LANE $(date -u +%H:%M:%S)] $*" | tee -a $D/logs/lanes.log; }

run_job() {
  local job=$1 M ARGS IT DESC
  case $job in
    rep2_no_dart)  M=abl_no_dart_rep2; IT=4; ARGS="$COMMON --demo-actor expert"
              DESC="Training-seed replicate 2 of abl_no_dart. ONLY change vs full recipe: iteration-0 demos from the clean expert (--demo-actor expert) instead of DART. Recipe otherwise: $BASE";;
    rep2_no_dr)    M=abl_no_dr_rep2; IT=4; ARGS="$COMMON --perturb none"
              DESC="Training-seed replicate 2 of abl_no_dr. ONLY change vs full recipe: all training data and DAgger rollouts under nominal only (--perturb none), no domain randomization (image augmentation unchanged). Recipe otherwise: $BASE";;
    rep2_no_wrist) M=abl_no_wrist_rep2; IT=4; ARGS="$COMMON --cameras front"
              DESC="Training-seed replicate 2 of abl_no_wrist. ONLY change vs full recipe: front camera only (--cameras front). Recipe otherwise: $BASE";;
    rep2_bc900)    M=abl_bc_equal_data_rep2; IT=0
              ARGS="--task lift --n-demos 900 --iterations 0 --train.epochs 20 --val-episodes 50 --num-workers 2 --train.num-threads 4 --train.data.decode-threads 2 --train.device auto --demo-seed-start 35000 --train.seed 1"
              DESC="Training-seed replicate 2 of abl_bc_equal_data: pure BC, no DAgger, on 900 DART demos (seeds 35000-35899, perturb mix, sigma 0.02 x U(0.5,1.5), failed demos dropped), 20 epochs from scratch, --train.seed 1, cameras front+right_wrist; final = last EMA ckpt, n_exec 2.";;
    rep2_full_ref) M=abl_full_ref_rep2; IT=4; ARGS="$COMMON"
              DESC="Training-seed replicate 2 of abl_full_ref (full recipe). Recipe: $BASE";;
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
      --num-episodes 200 --num-workers 3 --name exp_ablation_rep2_val --method $M \
      --notes "VALIDATION seeds 50000-50199 (not test). $DESC" >> $JL 2>&1 && touch $D/markers/val_${job}_$c
  done
  for c in nominal real_perturb; do
    [ -f $D/markers/test_${job}_$c ] && continue
    date -u > $D/markers/test_${job}_$c.started
    flock $D/eval.lock $PY -m learn.evaluate --policy learned --ckpt $CK --task lift --condition $c --seed-start 100000 \
      --num-episodes 100 --num-workers 3 --name exp_ablation_rep2_test --method $M \
      --notes "TEST seeds 100000-100099, evaluated once. $DESC" >> $JL 2>&1 && touch $D/markers/test_${job}_$c
  done
  log "DONE $job: $(grep -h '\[eval\] '$M' ' $JL | tail -4 | tr '\n' ' ')"
  # training data no longer needed once the final model is evaluated (disk budget); checkpoints/logs are kept
  if [ -f $D/markers/test_${job}_nominal ] && [ -f $D/markers/test_${job}_real_perturb ]; then
    rm -rf $D/$job/data && log "deleted $job/data (final model evaluated)"
  fi
}

for job in "$@"; do run_job $job; done
while true; do
  job=$(flock $D/queue3.lock bash -c "j=\$(head -n1 $D/queue3.txt 2>/dev/null); [ -n \"\$j\" ] && sed -i 1d $D/queue3.txt; echo \$j")
  [ -z "$job" ] && break
  run_job $job
done
log "lane finished"
