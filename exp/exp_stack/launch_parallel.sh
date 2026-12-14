#!/bin/bash
# 17:27 UTC: wait until the main run's iteration 4 is finished and its python process (PID $1) has exited, then run
#  - main  : beta-0 iterations 5-7 (run_recipe.sh, same args as before except 2 workers / 4 threads)
#  - seed1 : full recipe replicate, train seed 1, demos 10300-10599, rollouts 10300+1000*i+[0,n)   (2 workers, 2 threads)
#  - seed2 : full recipe replicate, train seed 2, demos 10600-10899, rollouts 10600+1000*i+[0,n)   (2 workers, 2 threads)
# (6 env workers in total; GPU-opportunistic training; seed runs validate on 50 val episodes/condition only, since their
#  test checkpoint = the iteration index selected for main, not selected on their own val numbers)
cd /home/qhhu/yushi/proj
PID=$1
until [ -f exp/exp_stack/main/ckpt/iter4/DONE ] && grep -q '"iter": 4,' exp/exp_stack/main/dagger_log.json; do sleep 5; done
while kill -0 $PID 2>/dev/null; do sleep 2; done
echo "[parallel] $(date -u) main iteration 4 finished; starting main beta-0 phase + seed1 + seed2" >> exp/exp_stack/main.log
exp/exp_stack/run_recipe.sh exp/exp_stack/main 0 10000 10000 2 4 100 exp_stack_val 7 &
exp/exp_stack/run_recipe.sh exp/exp_stack/seed1 1 10300 10300 2 2 50 exp_stack_seeds_val 7 &
exp/exp_stack/run_recipe.sh exp/exp_stack/seed2 2 10600 10600 2 2 50 exp_stack_seeds_val 7 &
wait
echo "[parallel] all finished $(date -u)" >> exp/exp_stack/main.log
