#!/bin/bash
# exp_push sort run: learn/README lighter sort recipe (200 DART demos, 12 BC epochs, <= 4000 steps/iteration,
# 100 rollouts/iteration, 3 cameras) + aux weight 1.0 + betas 0.5, 0, 0. GPU-only training.
# Seeds: demos 49000-49199, iteration i rollouts 49100 + 100*i + [0,100).
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
$PY exp/exp_push/push_dagger.py --dagger.task sort --dagger.out-dir exp/exp_push/sort_b \
  --dagger.n-demos 200 --dagger.demo-seed-start 49000 --dagger.dagger-seed-base 49100 --seed-stride 100 \
  --dagger.iterations 3 --dagger.rollouts-per-iter 100 --betas 0.5 0 0 \
  --dagger.train.epochs 12 --dagger.epochs-per-iter 8 --dagger.iter-max-steps 4000 \
  --dagger.train.aux-weight 1.0 --dagger.train.device auto --dagger.train.num-threads 4 \
  --dagger.val-episodes 100 --dagger.results-name exp_push_sort_val \
  --bf16-cpu --gpu-wait-s 3600 --gpu-only --method-prefix dagger "$@"
