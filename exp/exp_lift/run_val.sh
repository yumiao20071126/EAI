#!/bin/bash
# Extra VALIDATION evaluation (seeds within 50000-50199) for checkpoint selection; appends to results/exp_lift_val.json.
# usage: exp/exp_lift/run_val.sh CKPT TAG SEED_START NUM_EPISODES [N_EXEC]   (both conditions; env NW workers, default 6)
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
CKPT=$1; TAG=$2; S0=$3; N=$4; NEXEC=${5:-}
NW=${NW:-6}
if [ "$S0" -lt 50000 ] || [ $((S0 + N - 1)) -gt 50199 ]; then echo "val seeds must lie in 50000-50199"; exit 1; fi
EXTRA=()
if [ -n "$NEXEC" ]; then EXTRA=(--n-exec "$NEXEC"); fi
for c in nominal real_perturb; do
  echo "[run_val] $(date -u +%H:%M:%S) ckpt=$CKPT tag=$TAG cond=$c seeds=$S0+$N n_exec=${NEXEC:-default}"
  .venv/bin/python -m learn.evaluate --policy learned --ckpt "$CKPT" --task lift --condition "$c" \
      --seed-start "$S0" --num-episodes "$N" --num-workers "$NW" --name exp_lift_val --method "val:$TAG" \
      --notes "exp_lift validation for checkpoint selection ($TAG)" "${EXTRA[@]}"
done
echo "[run_val] $(date -u +%H:%M:%S) done"
