#!/bin/bash
# Wait for iteration 0 of the main run to finish (dagger_log.json has iter 0), then restart the same run from
# iteration 1 through exp/exp_stack/dagger_gpu.py (= learn.dagger + GPU-opportunistic training stages:
# GPU if >= 1.8 GB free within 4 min -> configured 8 epochs/iter; else CPU with 5000-step cap per iteration).
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PID=$1
until [ -f exp/exp_stack/main/dagger_log.json ] && grep -q '"iter": 0' exp/exp_stack/main/dagger_log.json; do sleep 5; done
echo "[relaunch] $(date -u) iter0 finished; killing pid $PID and children" >> exp/exp_stack/main.log
pkill -TERM -P $PID; kill -TERM $PID; sleep 5; pkill -KILL -P $PID 2>/dev/null; kill -KILL $PID 2>/dev/null
sleep 2
echo "[relaunch] $(date -u) restarting via dagger_gpu.py with --start-iter 1" >> exp/exp_stack/main.log
.venv/bin/python exp/exp_stack/dagger_gpu.py --task stack --out-dir exp/exp_stack/main --n-demos 300 --iterations 4 \
  --rollouts-per-iter 150 --train.epochs 20 --epochs-per-iter 8 --val-episodes 100 \
  --results-name exp_stack_val --num-workers 6 --demo-seed-start 10000 --dagger-seed-base 10000 \
  --train.device auto --start-iter 1 >> exp/exp_stack/main.log 2>&1
echo "EXIT2 $? $(date -u)" >> exp/exp_stack/main.log
