#!/bin/bash
# FINAL TEST evaluation (run ONCE per final model): seeds 100000-100099, conditions given as args (default nominal real_perturb).
# usage: final_test.sh <method> <ckpt> <n_exec> <notes> [conditions...]
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
METHOD=$1; CKPT=$2; NEXEC=$3; NOTES=$4; shift 4
CONDS=${@:-nominal real_perturb}
for c in $CONDS; do
  echo "[final_test] $(date -u) method=$METHOD cond=$c ckpt=$CKPT n_exec=$NEXEC"
  .venv/bin/python -m learn.evaluate --policy learned --ckpt "$CKPT" --task stack --condition "$c" \
     --seed-start 100000 --num-episodes 100 --num-workers 6 --n-exec "$NEXEC" \
     --name exp_stack_test --method "$METHOD" --notes "$NOTES"
done
echo "[final_test] done $(date -u)"
