#!/bin/bash
# Learnability A/B (stack): identical budget/seeds for teacher v1 and v2; only --expert-variant differs.
# 150 DART demos (seeds 45000-45149, mix) -> BC (4000 steps) -> 2 DAgger iters, beta 0 (pure student rollouts,
# 150 each, seeds 46000-46149 / 47000-47149), warm start, 2000 steps each -> val 50000-50099 nominal + real_perturb
# after every iteration. 2 env workers + 4 torch threads per run (two runs in parallel).
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
V=$1
.venv/bin/python -m learn.dagger --task stack --out-dir exp/teacher_v2/ab_stack_$V --expert-variant $V \
  --n-demos 150 --demo-seed-start 45000 --iterations 2 --rollouts-per-iter 150 --beta0 0 \
  --dagger-seed-base 45000 --num-workers 2 --train.num-threads 4 --train.device auto \
  --train.epochs 20 --train.max-steps 4000 --epochs-per-iter 6 --iter-max-steps 2000 \
  --val-episodes 100 --results-name teacher_v2_ab_stack_$V
