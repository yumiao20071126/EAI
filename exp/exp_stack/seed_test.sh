#!/bin/bash
# Training-seed replicate <name> (seed1|seed2): wait until its iteration 6 (= the iteration index selected for main) is
# finished, stop the run (iteration 7 is not needed), then evaluate iteration 6 ONCE on the test seeds 100000-100099
# (nominal, real_perturb, hard_perturb) -> results/exp_stack_seeds.json, method bc_dagger_<name>.
# usage: seed_test.sh <name> <recipe_bash_pid> <dagger_python_pid>
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
N=$1; RPID=$2; DPID=$3; OUT=exp/exp_stack/$N; LOG=$OUT.log
until [ -f $OUT/ckpt/iter6/DONE ] && grep -q '"iter": 6,' $OUT/dagger_log.json; do sleep 10; done
echo "[seed_test] $(date -u) iteration 6 finished -> stopping the run (iteration 7 not needed)" >> $LOG
kill -9 $RPID 2>/dev/null
pkill -TERM -P $DPID; kill -TERM $DPID; sleep 5; pkill -KILL -P $DPID 2>/dev/null; kill -KILL $DPID 2>/dev/null
rm -rf $OUT/data/iter7   # partial iteration-7 rollouts (never used)
NOTE="exp_stack training-seed replicate '$N' of the final recipe (same pipeline as main, different train seed and own
data seeds), checkpoint = iteration 6 (the iteration index selected for main on val; not re-selected); n_exec 2"
for c in nominal real_perturb hard_perturb; do
  .venv/bin/python -m learn.evaluate --policy learned --ckpt $OUT/ckpt/iter6/ckpt_last.pt --task stack --condition $c \
    --seed-start 100000 --num-episodes 100 --num-workers 2 --name exp_stack_seeds --method bc_dagger_$N \
    --notes "$NOTE" 2>&1 | grep -E "^\[eval\] .*: [0-9]+/|ERROR|errored" >> $LOG
done
echo "[seed_test] done $(date -u)" >> $LOG
