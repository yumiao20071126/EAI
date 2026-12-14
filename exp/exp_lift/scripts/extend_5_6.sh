#!/bin/bash
# Step 2 (improvement): after iterations 1-4 and their extra val evals are done, continue the main run with two
# pure-student DAgger iterations (beta0 0 -> beta 0) x 300 rollouts, same 2500-step cap; then extra val evals
# (50100-50199) for iteration 5 (while 6 trains) and 6 (after the loop). Never more than 6 env workers at once.
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
until grep -q "extra val done" exp/exp_lift/extra_val.log; do sleep 5; done
echo "$(date -u +%H:%M:%S) launching iterations 5-6"
.venv/bin/python -m learn.dagger --task lift --out-dir exp/exp_lift/main --num-workers 6 --n-demos 300 \
  --iterations 6 --rollouts-per-iter 300 --beta0 0 --train.epochs 20 --epochs-per-iter 8 --iter-max-steps 2500 \
  --val-episodes 100 --results-name exp_lift_val --dagger-seed-base 1000 --train.device auto --start-iter 5 \
  > exp/exp_lift/main_it5.log 2>&1 &
DPID=$!
LOG=exp/exp_lift/main_it5.log
until [ "$(grep -c 'train\] params' $LOG 2>/dev/null)" -ge 2 ] || ! kill -0 $DPID 2>/dev/null; do sleep 5; done
if [ -f exp/exp_lift/main/ckpt/iter5/DONE ]; then
  exp/exp_lift/run_val.sh exp/exp_lift/main/ckpt/iter5/ckpt_last.pt main_iter5 50100 100
fi
wait $DPID
echo "$(date -u +%H:%M:%S) dagger 5-6 exited with $?"
if [ -f exp/exp_lift/main/ckpt/iter6/DONE ]; then
  exp/exp_lift/run_val.sh exp/exp_lift/main/ckpt/iter6/ckpt_last.pt main_iter6 50100 100
fi
echo "extend done $(date -u +%H:%M:%S)"
