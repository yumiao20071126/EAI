#!/bin/bash
# After replicate REP finishes, evaluate its iteration-6 checkpoint (n_exec 1, the frozen recipe) ONCE on the test seeds
# under nominal, real_perturb and hard_perturb -> results/exp_lift_seeds.json (method bc_dagger_seed<REP>).
# 2 env workers (the other replicate may still be running with 2).
cd /home/qhhu/yushi/proj
REP=$1
until grep -q "rep$REP done" exp/exp_lift/rep$REP.log; do sleep 10; done
CK=exp/exp_lift/rep$REP/ckpt/iter6/ckpt_last.pt
test -f exp/exp_lift/rep$REP/ckpt/iter6/DONE || { echo "rep$REP iter6 missing"; exit 1; }
NOTES="bc_dagger_seed$REP: retrain of the final exp_lift bc_dagger recipe (300 DART demos, perturb mix, 20 BC epochs; DAgger iterations 1-4: 150 rollouts, beta 0.5/0.25/0.125/0.0625; iterations 5-6: 300 pure-student rollouts; 2500 warm-start steps per iteration) with a different model init / batch order (--train.seed $REP) and disjoint data seeds (demos $((300*REP))-$((300*REP+299)), DAgger seed base $((1000+300*REP))); final model = its iteration 6 with n_exec 1 (no re-selection on val); all trainings on GPU (cuda:0)."
NW=2 NEXEC=1 exp/exp_lift/run_test.sh $CK bc_dagger_seed$REP exp_lift_seeds "$NOTES" nominal real_perturb hard_perturb
