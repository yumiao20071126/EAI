#!/bin/bash
# Final TEST evaluation (seeds 100000-100099), used ONCE per final model and condition.
# usage: exp/exp_lift/run_test.sh CKPT METHOD RESULTS_NAME "NOTES" COND [COND ...]
#   COND in nominal | real_perturb | hard_perturb ; extra env: NW (workers, default 6), NEXEC (n_exec override)
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
CKPT=$1; METHOD=$2; NAME=$3; NOTES=$4; shift 4
NW=${NW:-6}
EXTRA=()
if [ -n "${NEXEC:-}" ]; then EXTRA=(--n-exec "$NEXEC"); fi
for c in "$@"; do
  echo "[run_test] $(date -u +%H:%M:%S) ckpt=$CKPT method=$METHOD cond=$c name=$NAME"
  .venv/bin/python -m learn.evaluate --policy learned --ckpt "$CKPT" --task lift --condition "$c" \
      --seed-start 100000 --num-episodes 100 --num-workers "$NW" --name "$NAME" --method "$METHOD" --notes "$NOTES" "${EXTRA[@]}"
done
echo "[run_test] $(date -u +%H:%M:%S) done"
