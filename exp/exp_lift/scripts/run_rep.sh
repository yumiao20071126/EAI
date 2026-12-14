#!/bin/bash
# Seed replicate of the final bc_dagger recipe (different model init via --train.seed AND different data seeds).
# usage: run_rep.sh REP(1|2) LAST_ITER(k)   -> exp/exp_lift/rep<REP>, iterations 0..min(k,4) with the capped recipe,
#        then (if k >= 5) pure-student iterations 5..k with 300 rollouts, exactly as in the main run.
# Each replicate: 2 env workers, 4 torch threads (two replicates in parallel: 4 workers / 8 threads; 2 workers left for diagnosis).
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
REP=$1; K=$2
OUT=exp/exp_lift/rep$REP
DEMO=$((300 * REP)); BASE=$((1000 + 300 * REP))
COMMON="--task lift --out-dir $OUT --num-workers 2 --n-demos 300 --demo-seed-start $DEMO --dagger-seed-base $BASE \
 --train.epochs 20 --epochs-per-iter 8 --iter-max-steps 2500 --val-episodes 100 --results-name exp_lift_rep${REP}_val \
 --train.device auto --train.num-threads 4 --train.seed $REP"
K1=$(( K < 4 ? K : 4 ))
echo "$(date -u +%H:%M:%S) rep$REP: iterations 0..$K1 (demos $DEMO..$((DEMO+299)), dagger seed base $BASE, train seed $REP)"
.venv/bin/python -m learn.dagger $COMMON --iterations $K1 --rollouts-per-iter 150 --beta0 0.5 --beta-decay 0.5
if [ "$K" -ge 5 ]; then
  echo "$(date -u +%H:%M:%S) rep$REP: pure-student iterations 5..$K"
  .venv/bin/python -m learn.dagger $COMMON --iterations $K --rollouts-per-iter 300 --beta0 0 --start-iter 5
fi
echo "$(date -u +%H:%M:%S) rep$REP done"
