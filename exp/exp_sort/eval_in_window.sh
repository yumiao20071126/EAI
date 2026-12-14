#!/bin/bash
# Run a VAL evaluation (2 conditions) of <ckpt> only while the cont run is in a GPU training phase (env workers free,
# cont uses 2 torch threads -> 6 eval workers keep me within 6 env workers / 8 torch threads).
# usage: eval_in_window.sh <ckpt> <method> <seed_start> <num_episodes> <wait_for_file_or_->
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
CKPT=$1; METHOD=$2; S0=$3; N=$4; WAITFILE=$5
LOG=exp/exp_sort/cont.log
if [ "$WAITFILE" != "-" ]; then until [ -f "$WAITFILE" ]; do sleep 10; done; fi
in_gpu_train() {  # last phase marker in cont.log is "expect GPU" and its training is not done yet
  local tailtxt
  tailtxt=$(awk '/-> expect (GPU|CPU)/{buf=""} {buf=buf"\n"$0} END{print buf}' $LOG)
  echo "$tailtxt" | grep -q -- "-> expect GPU" && ! echo "$tailtxt" | grep -q "\[train\] done"
}
until in_gpu_train; do sleep 10; done
echo "$(date -u +%H:%M:%S) window open -> eval $CKPT seeds $S0+$N"
DPID=$(pgrep -f "dagger_ext.py --out-dir exp/exp_sort/cont" | head -1)
TRPID=$(ps -o pid= --ppid $DPID --sort=start_time | tail -1 | tr -d ' ')
echo "cont pid $DPID, training subprocess $TRPID"
( for c in nominal real_perturb; do
  /home/qhhu/yushi/proj/.venv/bin/python -m learn.evaluate --policy learned --ckpt $CKPT --task sort --condition $c \
    --seed-start $S0 --num-episodes $N --num-workers ${WORKERS:-6} --name exp_sort_val --method "$METHOD" --notes "exp_sort val eval"
  done ) &
EPID=$!
exp/exp_sort/hold_cont.sh $EPID $TRPID
wait $EPID
echo "$(date -u +%H:%M:%S) eval done"
