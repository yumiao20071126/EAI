#!/bin/bash
# For DAgger iteration i (1..4) of the main run: evaluate its checkpoint on the extra val seeds 50100-50199 (both
# conditions) while iteration i+1 TRAINS (no overlap with the loop's own collection / val phases); iteration 4 after the
# loop ends. Appends to results/exp_lift_val.json (method val:main_iter<i>).
cd /home/qhhu/yushi/proj
LOG=exp/exp_lift/main_it1.log
for i in 1 2 3 4; do
  if [ $i -lt 4 ]; then
    until [ "$(grep -c 'train\] params' $LOG)" -ge $((i + 1)) ]; do sleep 5; done
  else
    until grep -q "\[dagger\] ===== iter 4" $LOG; do sleep 5; done
  fi
  test -f exp/exp_lift/main/ckpt/iter$i/DONE || { echo "iter$i not DONE"; continue; }
  exp/exp_lift/run_val.sh exp/exp_lift/main/ckpt/iter$i/ckpt_last.pt main_iter$i 50100 100
done
echo "extra val done $(date -u +%H:%M:%S)"
