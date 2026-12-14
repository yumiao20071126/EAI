#!/bin/bash
# exp_push stack run A: default recipe + 6 DAgger iterations, 200 rollouts/iter, capped steps per iter, 100 val eps/cond
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
$PY -m learn.dagger --task stack --out-dir exp/exp_push/stack_a --num-workers 4 \
  --n-demos 300 --demo-seed-start 40000 --dagger-seed-base 41000 \
  --iterations 6 --rollouts-per-iter 200 --beta0 0.5 --beta-decay 0.5 \
  --train.epochs 20 --epochs-per-iter 8 --iter-max-steps 6000 --train.device auto --train.num-threads 8 \
  --val-episodes 100 --results-name exp_push_stack_val "$@"
