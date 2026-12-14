#!/bin/bash
# r2_stack fixed-recipe driver (pre-registered in exp/r2_stack/RECIPE.md). Do not change recipe flags here.
# Usage: run_recipe.sh <run> <train_seed> <block_start>
#   iteration 0: 300 DART demos on seeds block_start + [0,300); iteration i>=1: 200 rollouts on
#   block_start + 300 + 200*(i-1) + [0,200), beta_i = 0.5, 0.25, 0, 0, 0, 0.
# Infrastructure-only knobs (NW env workers, NT torch threads) are re-read from exp/r2_stack/res_<run>.env before every
# iteration/attempt. A file exp/r2_stack/PAUSE_<run> makes the driver wait before starting the next iteration.
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
RUN=$1; TSEED=$2; S0=$3
D=exp/r2_stack
OUT=$D/$RUN
BETAS=(1.0 0.5 0.25 0 0 0 0)
mkdir -p $OUT

iter_done() {  # iteration finished = DONE marker + a dagger_log record with val results
  $PY - "$OUT" "$1" <<'EOF'
import json, sys, pathlib
out, i = pathlib.Path(sys.argv[1]), int(sys.argv[2])
p = out / "dagger_log.json"
ok = (out / "ckpt" / f"iter{i}" / "DONE").exists() and p.exists() and \
     any(r.get("iter") == i and r.get("val") for r in json.load(open(p)))
sys.exit(0 if ok else 1)
EOF
}

for i in 0 1 2 3 4 5 6; do
  if iter_done $i; then echo "[driver] $(date -u +%H:%M:%S) $RUN iter $i already complete -> skip"; continue; fi
  while [ -e $D/PAUSE_$RUN ]; do sleep 20; done
  BETA=${BETAS[$i]}
  if [ $i -eq 0 ]; then BASE=$S0; BETA=0.5; else BASE=$((S0 + 300 + 200*(i-1) - 1000*i)); fi
  ok=0
  for attempt in 1 2 3 4; do
    source $D/res_$RUN.env   # NW, NT
    echo "[driver] $(date -u +%H:%M:%S) $RUN iter $i attempt $attempt beta=$BETA base=$BASE (seeds $((BASE+1000*i))..) NW=$NW NT=$NT"
    $PY -m learn.dagger --task stack --out-dir $OUT --num-workers $NW \
      --n-demos 300 --demo-actor dart --expert-variant v1 --demo-seed-start $S0 \
      --noise-std 0.02 --noise-corr 0.0 --noise-scale-range 0.5 1.5 --perturb mix \
      --iterations 6 --rollouts-per-iter 200 --beta0 $BETA --beta-decay 1.0 --dagger-seed-base $BASE \
      --epochs-per-iter 8 --iter-max-steps 6000 --warm-start \
      --train.epochs 20 --train.aux-weight 0.1 --train.default-n-exec 2 --train.seed $TSEED \
      --train.device auto --train.num-threads $NT \
      --val-seed-start 50000 --val-episodes 100 --val-conditions nominal real_perturb --results-name r2_stack_val \
      --start-iter $i --stop-iter $i
    rc=$?
    cp $OUT/dagger_config.json $OUT/dagger_config_iter$i.json 2>/dev/null
    if [ $rc -eq 0 ] && iter_done $i; then ok=1; break; fi
    echo "[driver] $(date -u +%H:%M:%S) $RUN iter $i attempt $attempt FAILED (rc=$rc); retrying in 60 s"
    sleep 60
  done
  if [ $ok -ne 1 ]; then echo "[driver] $(date -u +%H:%M:%S) $RUN iter $i gave up after 4 attempts"; exit 1; fi
  echo "[driver] $(date -u +%H:%M:%S) $RUN iter $i COMPLETE"
done
echo "[driver] $(date -u +%H:%M:%S) $RUN ALL ITERATIONS COMPLETE"
touch $OUT/FINAL_DONE
