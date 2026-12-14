#!/bin/bash
# Run the bc (iteration-0 checkpoint) TEST evals once the restarted loop is in its iteration-1 TRAINING phase
# (so my env workers never exceed 6: the loop uses none while training).
cd /home/qhhu/yushi/proj
until [ -f exp/exp_lift/main_it1.log ] && grep -q "train\] params" exp/exp_lift/main_it1.log; do sleep 5; done
test -f exp/exp_lift/main/ckpt/iter0/DONE || { echo "iter0 not DONE"; exit 1; }
NOTES="bc = exp_lift main run iteration-0 checkpoint (no DAgger): BC on 287 successful DART demos (seeds 0-299; 10 seeds lost to EGL infrastructure errors, 3 failed demos dropped), DART sigma 0.02 rad x U(0.5,1.5) white noise on executed arm targets, labels = clean privileged-expert actions, perturb mix (odd seeds real(), even nominal), 20 epochs = 6000 steps batch 64 on CPU, default learn/ model (0.99M params; front + right_wrist RGB 96x128 + 12-d measured joints; 10-step action chunks; aux privileged-state loss 0.1; EMA 0.995 weights), n_exec 2."
exp/exp_lift/run_test.sh exp/exp_lift/main/ckpt/iter0/ckpt_last.pt bc exp_lift_test "$NOTES" nominal real_perturb
