#!/bin/bash
# FINAL TEST (run once per task): test_final.sh <ckpt> <task> <workers> "<notes>"
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
CK=$1; T=$2; W=$3; NOTES=$4
for c in nominal real_perturb hard_perturb; do
  /home/qhhu/yushi/proj/.venv/bin/python -m learn.evaluate --policy learned --ckpt $CK --task $T --condition $c \
     --seed-start 100000 --num-episodes 100 --num-workers $W --name exp_push_test --method bc_dagger_explore \
     --notes "$NOTES" 2>&1 | grep -E "^\[eval\] .*(nominal|real_perturb|hard_perturb):|ERROR|Traceback|Error"
done
