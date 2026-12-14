#!/bin/bash
# usage: eval_ab.sh <ckpt> <task> <method-tag> <workers> <seed_start> <n_eps> [extra learn.evaluate args...]
# val-seed evaluation for both conditions -> results/exp_push_<task>_val.json
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
CK=$1; T=$2; TAG=$3; W=$4; S=$5; N=$6; shift 6
for c in nominal real_perturb; do
  /home/qhhu/yushi/proj/.venv/bin/python -m learn.evaluate --policy learned --ckpt $CK --task $T --condition $c \
     --seed-start $S --num-episodes $N --num-workers $W --name exp_push_${T}_val --method "$TAG" \
     --notes "exp_push val A/B: $TAG" "$@" 2>&1 | grep -E "^\[eval\] .*(/nominal|/real_perturb):|ERROR|Traceback"
done
