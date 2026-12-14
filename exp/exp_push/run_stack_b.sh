#!/bin/bash
# exp_push stack run B = run A recipe but aux-loss weight 1.0; iter 0 = the aux1 BC checkpoint trained on run A's
# iter-0 demos (bcab/stack_aux1, copied to stack_b/ckpt/iter0; stack_b/data/iter0 -> stack_a/data/iter0).
# betas via stack_b/schedule_override.json ([0.5, 0.25, 0, 0, 0, 0]); rollout seeds 41500+1000*i+[0,200).
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
$PY exp/exp_push/push_dagger.py --dagger.task stack --dagger.out-dir exp/exp_push/stack_b \
  --dagger.n-demos 300 --dagger.demo-seed-start 40000 --dagger.dagger-seed-base 41500 \
  --dagger.iterations 6 --dagger.rollouts-per-iter 200 \
  --dagger.train.epochs 20 --dagger.epochs-per-iter 8 --dagger.iter-max-steps 6000 \
  --dagger.train.aux-weight 1.0 --dagger.train.device auto \
  --dagger.val-episodes 100 --dagger.results-name exp_push_stack_val \
  --bf16-cpu --gpu-wait-s 20 --gpu-race-s 1500 --method-prefix dagger "$@"
