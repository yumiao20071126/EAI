#!/bin/bash
# Wait for the iteration-0 summary of the main run, stop that dagger process tree at the iteration boundary and
# continue iterations 1-4 with --iter-max-steps 2500 (CPU budget under machine load ~90-170).
cd /home/qhhu/yushi/proj
MAINPID=3632289
until grep -qE "\[dagger\] ===== iter 0" exp/exp_lift/main.log; do sleep 2; done
desc() { local p=$1; for c in $(ps -o pid= --ppid $p); do desc $c; echo $c; done; }
KIDS=$(desc $MAINPID)
kill $MAINPID $KIDS 2>/dev/null
sleep 3
kill -9 $MAINPID $KIDS 2>/dev/null
echo "$(date -u +%H:%M:%S) stopped main dagger ($MAINPID + children: $KIDS)"
# remove partial iteration-1 artefacts of the killed process (tmp files only; finished episodes are kept/resumed)
find exp/exp_lift/main/data -name "*.tmp*" -delete 2>/dev/null
export MUJOCO_GL=egl
nohup .venv/bin/python -m learn.dagger --task lift --out-dir exp/exp_lift/main --num-workers 6 --n-demos 300 \
  --iterations 4 --rollouts-per-iter 150 --train.epochs 20 --epochs-per-iter 8 --iter-max-steps 2500 \
  --val-episodes 100 --results-name exp_lift_val --dagger-seed-base 1000 --train.device auto --start-iter 1 \
  > exp/exp_lift/main_it1.log 2>&1 &
echo "$(date -u +%H:%M:%S) restarted iterations 1-4 with --iter-max-steps 2500, pid $!"
