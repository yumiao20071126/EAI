#!/bin/bash
# Usage: exp/r2_lift/scripts/confirm.sh <method> <ckpt> [conditions...]     (env: NW = env workers, default 6)
# Confirmatory evaluation on seeds 100100-100199, ONCE per (method, condition): a marker file is created before the
# run and any later call for the same cell is refused. Evaluations are serialized with flock (single writer of
# results/r2_lift_confirm.json). CPU inference, 1 torch thread per worker (learn.evaluate worker default), n_exec 2.
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
METHOD=$1; CKPT=$2; shift 2
CONDS=${@:-nominal real_perturb hard_perturb}
NW=${NW:-6}
MK=exp/r2_lift/markers; mkdir -p $MK
case $METHOD in
  bc_v2) DESC="iteration 0 (BC on 300 DART demos, 20 epochs) of the seed-0 run exp/r2_lift/s0";;
  bc_dagger_v2) DESC="final = last DAgger iteration (iter 6, no selection) of the seed-0 run exp/r2_lift/s0";;
  bc_dagger_v2_seed1) DESC="final = last DAgger iteration (iter 6, no selection) of the seed-1 run exp/r2_lift/s1 (different data seeds, --train.seed 1)";;
  *) echo "unknown method $METHOD"; exit 1;;
esac
[ -f "$CKPT" ] || { echo "missing ckpt $CKPT"; exit 1; }
NOTES="CONFIRMATORY test seeds 100100-100199 (round-2 pre-registration item 3), evaluated once per condition. r2_lift fixed recipe (exp/r2_lift/RECIPE.md, written before training): teacher v1 (teacher_v2 agent did not recommend v2), 300 DART demos (sigma 0.02, perturb mix) -> BC 20 epochs -> 6 DAgger iterations beta 0.5/0.25/0/0/0/0 x 200 rollouts, warm start, <=6000 optimizer steps/iteration, aux 0.1. Model: $DESC. Execution: n_exec 2, CPU inference, 1 torch thread per worker, env images 96x128 native, cameras front+right_wrist."
for c in $CONDS; do
  if [ -e $MK/confirm_${METHOD}_${c} ]; then echo "[confirm] $METHOD $c already evaluated (marker exists) -> SKIP"; continue; fi
  (
    flock 9
    date -u +%FT%T > $MK/confirm_${METHOD}_${c}
    echo "[confirm] $(date -u +%FT%T) start $METHOD $c ckpt=$CKPT sha256=$(sha256sum $CKPT | cut -c1-16) NW=$NW"
    $PY -m learn.evaluate --policy learned --ckpt $CKPT --task lift --condition $c --seed-start 100100 \
      --num-episodes 100 --num-workers $NW --device cpu --n-exec 2 --name r2_lift_confirm --method $METHOD \
      --notes "$NOTES"
    echo "[confirm] $(date -u +%FT%T) end $METHOD $c rc=$?"
  ) 9>exp/r2_lift/confirm.lock
done
