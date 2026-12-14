#!/bin/bash
# FINAL TEST evaluation (seeds 100000-100099), run ONCE per final model and condition.
# usage: exp/exp_sort/run_test.sh <method: bc|bc_dagger|...> <ckpt> <results-name> "<notes>" <condition> [<condition> ...]
set -e
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
method=$1; ckpt=$2; name=$3; notes=$4; shift 4
for c in "$@"; do
  echo "[run_test] $(date -u) method=$method cond=$c ckpt=$ckpt -> results/$name.json"
  $PY -m learn.evaluate --policy learned --ckpt "$ckpt" --task sort --condition "$c" \
      --seed-start 100000 --num-episodes 100 --num-workers 6 --name "$name" --method "$method" --notes "$notes"
done
