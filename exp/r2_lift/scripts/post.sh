#!/bin/bash
# After each run is final (RUN_FINAL written by run_seed.sh after its iteration-6 val), run the confirmatory evals once.
# Env workers: 3 while the other training run is still active (total <= 6), else 6.
cd /home/qhhu/yushi/proj
nw() { if [ -f exp/r2_lift/s0/RUN_FINAL ] && [ -f exp/r2_lift/s1/RUN_FINAL ]; then echo 6; else echo 3; fi; }
until [ -f exp/r2_lift/s0/RUN_FINAL ]; do sleep 10; done
echo "[post] $(date -u +%FT%T) s0 final"
NW=$(nw) bash exp/r2_lift/scripts/confirm.sh bc_dagger_v2 exp/r2_lift/s0/ckpt/iter6/ckpt_last.pt nominal
NW=$(nw) bash exp/r2_lift/scripts/confirm.sh bc_dagger_v2 exp/r2_lift/s0/ckpt/iter6/ckpt_last.pt real_perturb
NW=$(nw) bash exp/r2_lift/scripts/confirm.sh bc_dagger_v2 exp/r2_lift/s0/ckpt/iter6/ckpt_last.pt hard_perturb
NW=$(nw) bash exp/r2_lift/scripts/confirm.sh bc_v2 exp/r2_lift/s0/ckpt/iter0/ckpt_last.pt nominal
NW=$(nw) bash exp/r2_lift/scripts/confirm.sh bc_v2 exp/r2_lift/s0/ckpt/iter0/ckpt_last.pt real_perturb
NW=$(nw) bash exp/r2_lift/scripts/confirm.sh bc_v2 exp/r2_lift/s0/ckpt/iter0/ckpt_last.pt hard_perturb
until [ -f exp/r2_lift/s1/RUN_FINAL ]; do sleep 10; done
echo "[post] $(date -u +%FT%T) s1 final"
NW=6 bash exp/r2_lift/scripts/confirm.sh bc_dagger_v2_seed1 exp/r2_lift/s1/ckpt/iter6/ckpt_last.pt nominal real_perturb hard_perturb
echo "[post] $(date -u +%FT%T) all confirmatory evals done"
