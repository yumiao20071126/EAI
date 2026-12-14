#!/bin/bash
# Replicate 2 of the stack learnability A/B: same budget as run_ab_stack.sh, fresh seeds
# (demos 45500-45649, DAgger 46500-46649 / 47500-47649, training seed 1). Usage: run_ab_stack_rep2.sh <variant> <threads>
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
V=$1
TH=${2:-4}
.venv/bin/python -m learn.dagger --task stack --out-dir exp/teacher_v2/ab_stack_rep2_$V --expert-variant $V \
  --n-demos 150 --demo-seed-start 45500 --iterations 2 --rollouts-per-iter 150 --beta0 0 \
  --dagger-seed-base 45500 --num-workers 2 --train.num-threads $TH --train.device auto --train.seed 1 \
  --train.epochs 20 --train.max-steps 4000 --epochs-per-iter 6 --iter-max-steps 2000 \
  --val-episodes 100 --results-name teacher_v2_ab_stack_rep2_$V
