#!/bin/bash
# Training-seed replicate of the FINAL conv recipe (= main recipe iters 0-3 + 200 extra DART demos + dagger_ext
# continuation up to iteration LAST), with its own disjoint training seeds and torch seed.
# usage: replicate.sh <rep 1|2> <LAST iteration> <workers>
set -e
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
REP=$1; LAST=$2; NW=${3:-6}
if [ "$REP" = 1 ]; then DEMO=20400; BASE=20100; EXTRA=20800; CBASE=20300; else DEMO=20600; BASE=20200; EXTRA=24700; CBASE=20500; fi
OUT=exp/exp_sort/rep$REP
echo "$(date -u +%H:%M:%S) rep$REP: demos $DEMO+200, dagger iters at $BASE+1000*i, extra demos $EXTRA+200, cont at $CBASE+1000*i"
# (1) main recipe, iterations 0..3 (val only at the end: --val-episodes is used for every iteration by learn.dagger,
#     so run it with a tiny val set and do the real val later)
$PY -m learn.dagger --task sort --out-dir $OUT/main --n-demos 200 --iterations 3 --rollouts-per-iter 100 \
  --train.epochs 12 --iter-max-steps 4000 --val-episodes 1 --val-conditions nominal --num-workers $NW \
  --demo-seed-start $DEMO --dagger-seed-base $BASE --train.device auto --train.seed $REP
# (2) 200 extra DART demos
$PY -m learn.collect --task sort --out-dir $OUT/extra --actor dart --num-episodes 200 --seed-start $EXTRA \
  --perturb mix --num-workers $NW --jpeg-quality 80
# (3) continuation iterations 4..LAST (val on 1 episode only; the real val is done separately)
$PY exp/exp_sort/dagger_ext.py --out-dir $OUT/cont --init-ckpt $OUT/main/ckpt/iter3/ckpt_last.pt \
  --base-dirs $OUT/main/data/iter0 $OUT/main/data/iter1 $OUT/main/data/iter2 $OUT/main/data/iter3 $OUT/extra \
  --start-iter 4 --iterations $LAST --rollouts 150 --max-steps 4000 --seed-base $CBASE --jpeg-quality 80 \
  --num-workers $NW --val-episodes 1 --results-name none --tag rep$REP --train-seed $REP
echo "$(date -u +%H:%M:%S) rep$REP done -> $OUT/cont/ckpt/iter$LAST/ckpt_last.pt"
