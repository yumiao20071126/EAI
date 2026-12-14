#!/bin/bash
# Usage: exp/r2_lift/scripts/run_seed.sh s0|s1     (env overrides: NW, NT, DEV, START_SEG=A|B)
# Pre-registered fixed recipe (exp/r2_lift/RECIPE.md) for one training seed:
#   segment A = iterations 0-2 (300 DART demos -> BC 20 epochs; beta 0.5, 0.25), segment B = iterations 3-6 (beta 0).
# Both segments are the unmodified learn.dagger loop (resumable: existing episodes / DONE trainings are skipped).
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
RUN=$1
case $RUN in
  s0) TSEED=0; DEMO=5000; BASE_A=5000; BASE_B=2400;;
  s1) TSEED=1; DEMO=5600; BASE_A=5200; BASE_B=3600;;
  *) echo "unknown run $RUN"; exit 1;;
esac
NW=${NW:-3}; NT=${NT:-4}; DEV=${DEV:-auto}; START_SEG=${START_SEG:-A}
OUT=exp/r2_lift/$RUN
COMMON="--task lift --out-dir $OUT --num-workers $NW --n-demos 300 --demo-actor dart --expert-variant v1 \
  --demo-seed-start $DEMO --noise-std 0.02 --noise-corr 0.0 --noise-scale-range 0.5 1.5 --perturb mix \
  --iterations 6 --rollouts-per-iter 200 --train.epochs 20 --epochs-per-iter 8 --iter-max-steps 6000 --warm-start \
  --train.aux-weight 0.1 --train.default-n-exec 2 --train.seed $TSEED --train.device $DEV --train.num-threads $NT \
  --val-seed-start 50000 --val-episodes 100 --val-conditions nominal real_perturb --results-name r2_lift_val_$RUN"
echo "[run_seed] $(date -u +%FT%T) RUN=$RUN NW=$NW NT=$NT DEV=$DEV START_SEG=$START_SEG"
if [ "$START_SEG" = "A" ]; then
  echo "[run_seed] $(date -u +%FT%T) segment A (iterations 0-2) start"
  $PY -m learn.dagger $COMMON --dagger-seed-base $BASE_A --beta0 0.5 --beta-decay 0.5 --stop-iter 2
  rc=$?
  cp $OUT/dagger_config.json $OUT/dagger_config_segA.json
  if [ $rc -ne 0 ]; then echo "[run_seed] $(date -u +%FT%T) segment A FAILED rc=$rc"; exit $rc; fi
fi
echo "[run_seed] $(date -u +%FT%T) segment B (iterations 3-6) start"
$PY -m learn.dagger $COMMON --dagger-seed-base $BASE_B --beta0 0.0 --beta-decay 0.5 --start-iter 3
rc=$?
cp $OUT/dagger_config.json $OUT/dagger_config_segB.json
echo "[run_seed] $(date -u +%FT%T) segment B finished rc=$rc"
[ $rc -eq 0 ] && touch $OUT/RUN_FINAL
exit $rc
