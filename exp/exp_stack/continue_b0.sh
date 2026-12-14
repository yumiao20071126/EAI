#!/bin/bash
# Main run, from iteration 3 on (robust driver, started ~17:28 UTC after the 17:16 crash):
#  phase A: README schedule iterations 3-4 (beta 0.125, 0.0625; 150 rollouts)            -- retried up to 3x (resumable)
#  phase B: only if iteration 4 finished: beta = 0 iterations 5..LAST, 200 rollouts/iter  -- retried up to 3x
# Each attempt starts at the first iteration that is not finished (ckpt DONE + entry in dagger_log.json).
# Rollout seeds: 10000 + 1000*i + [0, n)  (13000.., 14000.., 15000-15199, 16000-16199, 17000-17199).
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
LAST=${1:-7}
COMMON="--task stack --out-dir exp/exp_stack/main --n-demos 300 --train.epochs 20 --epochs-per-iter 8 --val-episodes 100
  --results-name exp_stack_val --num-workers 6 --demo-seed-start 10000 --dagger-seed-base 10000 --train.device auto"
done_iter() { [ -f exp/exp_stack/main/ckpt/iter$1/DONE ] && grep -q "\"iter\": $1," exp/exp_stack/main/dagger_log.json; }
first_todo() { for i in $(seq $1 $2); do done_iter $i || { echo $i; return; }; done; echo none; }
for attempt in 1 2 3; do
  S=$(first_todo 3 4); [ "$S" = none ] && break
  echo "[driver] $(date -u) phase A attempt $attempt (iterations $S-4)" >> exp/exp_stack/main.log
  .venv/bin/python exp/exp_stack/dagger_gpu.py $COMMON --iterations 4 --rollouts-per-iter 150 --start-iter $S \
     >> exp/exp_stack/main.log 2>&1
  echo "[driver] phase A exit $? $(date -u)" >> exp/exp_stack/main.log
done
done_iter 4 || { echo "[driver] iteration 4 not finished -> stop" >> exp/exp_stack/main.log; exit 1; }
for attempt in 1 2 3; do
  S=$(first_todo 5 $LAST); [ "$S" = none ] && break
  echo "[driver] $(date -u) phase B attempt $attempt (beta=0 iterations $S-$LAST)" >> exp/exp_stack/main.log
  .venv/bin/python exp/exp_stack/dagger_gpu.py $COMMON --iterations $LAST --rollouts-per-iter 200 --beta0 0 \
     --start-iter $S >> exp/exp_stack/main.log 2>&1
  echo "[driver] phase B exit $? $(date -u)" >> exp/exp_stack/main.log
done
echo "[driver] finished $(date -u)" >> exp/exp_stack/main.log
