#!/bin/bash
# Confirmatory evaluation on seeds 100100-100199: each (method, condition) is evaluated exactly ONCE.
# Usage: confirm.sh <run> <iter> <method> [NW]
# A marker exp/r2_stack/markers/confirm_<method>_<cond>.started is written BEFORE each evaluation; if it exists the cell
# is never re-run by this script (a crashed cell needs a logged manual decision).
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
RUN=$1; IT=$2; METHOD=$3; NW=${4:-3}
D=exp/r2_stack
CK=$D/$RUN/ckpt/iter$IT/ckpt_last.pt
M=$D/markers; mkdir -p $M
case $RUN in seed0) TS=0;; seed1) TS=1;; *) echo "unknown run $RUN"; exit 1;; esac
[ -f $CK ] && [ -f $D/$RUN/ckpt/iter$IT/DONE ] || { echo "[confirm] $CK missing or not DONE"; exit 1; }
SHA=$(sha256sum $CK | cut -c1-16)
for cond in nominal real_perturb hard_perturb; do
  if [ -e $M/confirm_${METHOD}_${cond}.started ]; then
    echo "[confirm] $METHOD $cond already started at $(cat $M/confirm_${METHOD}_${cond}.started) -> NOT re-running"; continue
  fi
  date -u +%FT%T > $M/confirm_${METHOD}_${cond}.started
  NOTES="r2_stack round-2 confirmatory (seeds 100100-100199, evaluated once). Fixed pre-registered recipe exp/r2_stack/RECIPE.md; TEACHER v1 (teacher_v2 agent did not recommend v2); run $RUN (train seed $TS), iteration $IT = fixed index, no checkpoint selection; n_exec 2; CPU inference, 1 torch thread per worker; ckpt sha256 $SHA..."
  CMD="$PY -m learn.evaluate --policy learned --ckpt $CK --task stack --condition $cond --seed-start 100100 --num-episodes 100 --num-workers $NW --device cpu --n-exec 2 --name r2_stack_confirm --method $METHOD"
  echo "[confirm] $(date -u +%FT%T) START $CMD --notes \"$NOTES\"" | tee -a $D/confirm_commands.log
  $CMD --notes "$NOTES"
  rc=$?
  echo "[confirm] $(date -u +%FT%T) END $METHOD $cond rc=$rc" | tee -a $D/confirm_commands.log
  [ $rc -eq 0 ] && date -u +%FT%T > $M/confirm_${METHOD}_${cond}.done
done
