#!/bin/bash
# The exp_stack stack recipe, as run in exp/exp_stack/main, for one out dir (used for the main run's beta-0 phase and for
# the training-seed replicates):
#   iteration 0     : 300 DART demos (perturb mix) -> BC 20 epochs
#   iterations 1-4  : README schedule beta = 0.5, 0.25, 0.125, 0.0625, 150 rollouts/iteration
#   iterations 5-7  : beta = 0 (pure student rollouts), 200 rollouts/iteration
#   every DAgger iteration: warm start, 8 epochs over the aggregate, capped at 8000 steps on GPU / 5000 on CPU
#   (exp/exp_stack/dagger_gpu.py), aux weight 0.1 (default), n_exec 2 (default)
# usage: run_recipe.sh <out_dir> <train_seed> <demo_seed_start> <dagger_seed_base> <workers> <threads> <val_eps> <results_name> [LAST]
# Each phase is retried up to 3x, starting at the first unfinished iteration (ckpt DONE + entry in dagger_log.json).
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
OUT=$1; TSEED=$2; DEMO=$3; BASE=$4; W=$5; TH=$6; VAL=$7; RES=$8; LAST=${9:-7}
LOG=$OUT.log
COMMON="--task stack --out-dir $OUT --n-demos 300 --demo-seed-start $DEMO --dagger-seed-base $BASE --train.seed $TSEED
  --train.epochs 20 --epochs-per-iter 8 --val-episodes $VAL --results-name $RES --num-workers $W
  --train.num-threads $TH --train.device auto"
done_iter() { [ -f $OUT/ckpt/iter$1/DONE ] && grep -q "\"iter\": $1," $OUT/dagger_log.json 2>/dev/null; }
first_todo() { for i in $(seq $1 $2); do done_iter $i || { echo $i; return; }; done; echo none; }
for attempt in 1 2 3; do
  S=$(first_todo 0 4); [ "$S" = none ] && break
  echo "[recipe] $(date -u) phase A attempt $attempt (iterations $S-4)" >> $LOG
  .venv/bin/python exp/exp_stack/dagger_gpu.py $COMMON --iterations 4 --rollouts-per-iter 150 --start-iter $S >> $LOG 2>&1
  echo "[recipe] phase A exit $? $(date -u)" >> $LOG
done
done_iter 4 || { echo "[recipe] iteration 4 not finished -> stop" >> $LOG; exit 1; }
for attempt in 1 2 3; do
  S=$(first_todo 5 $LAST); [ "$S" = none ] && break
  echo "[recipe] $(date -u) phase B attempt $attempt (beta=0 iterations $S-$LAST)" >> $LOG
  .venv/bin/python exp/exp_stack/dagger_gpu.py $COMMON --iterations $LAST --rollouts-per-iter 200 --beta0 0 \
     --start-iter $S >> $LOG 2>&1
  echo "[recipe] phase B exit $? $(date -u)" >> $LOG
done
echo "[recipe] finished $(date -u)" >> $LOG
