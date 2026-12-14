#!/bin/bash
# exp_push stack run A, continued from iter 1 with the push driver (same recipe; adds bf16 autocast when training
# falls back to CPU and waits up to 120 s for a free GPU before each training).
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
$PY exp/exp_push/push_dagger.py --dagger.task stack --dagger.out-dir exp/exp_push/stack_a --dagger.num-workers 4 \
  --dagger.n-demos 300 --dagger.demo-seed-start 40000 --dagger.dagger-seed-base 41000 \
  --dagger.iterations 6 --dagger.rollouts-per-iter 200 --dagger.beta0 0.5 --dagger.beta-decay 0.5 \
  --dagger.train.epochs 20 --dagger.epochs-per-iter 8 --dagger.iter-max-steps 6000 \
  --dagger.train.device auto --dagger.train.num-threads 8 \
  --dagger.val-episodes 100 --dagger.results-name exp_push_stack_val \
  --bf16-cpu --gpu-wait-s 120 --method-prefix dagger "$@"
