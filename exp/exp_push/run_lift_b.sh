#!/bin/bash
# exp_push lift run: default lift recipe + aux weight 1.0 + betas 0.5, 0, 0 (3 DAgger iterations x 150 rollouts),
# <= 4000 steps per DAgger iteration. Seeds: demos 48000-48299, iter i rollouts 48150 + 150*i + [0,150).
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
$PY exp/exp_push/push_dagger.py --dagger.task lift --dagger.out-dir exp/exp_push/lift_b \
  --dagger.n-demos 300 --dagger.demo-seed-start 48000 --dagger.dagger-seed-base 48150 --seed-stride 150 \
  --dagger.iterations 3 --dagger.rollouts-per-iter 150 --betas 0.5 0 0 \
  --dagger.train.epochs 20 --dagger.epochs-per-iter 8 --dagger.iter-max-steps 4000 \
  --dagger.train.aux-weight 1.0 --dagger.train.device auto --dagger.train.num-threads 4 \
  --dagger.val-episodes 100 --dagger.results-name exp_push_lift_val \
  --bf16-cpu --gpu-wait-s 3600 --gpu-race-s 1800 --method-prefix dagger "$@"
