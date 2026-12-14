#!/usr/bin/env bash
# exp_ablation: held-out hard_perturb TEST evaluation (eval-only), each final checkpoint ONCE, run only after the
# corresponding trainings are finished (frozen). Nothing is trained, tuned or selected on these numbers.
# usage: bash exp/exp_ablation/hard_evals.sh <results-name> <job>=<method> [...]
#   e.g. bash exp/exp_ablation/hard_evals.sh exp_ablation_test no_dart=abl_no_dart no_dr=abl_no_dr
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
D=exp/exp_ablation
NAME=$1; shift
TASK=${TASK:-lift}   # TASK=stack for the stack ablations (job dirs stack_*)
for jm in "$@"; do
  job=${jm%%=*}; M=${jm#*=}
  IT=4; [[ $job == *bc900 ]] && IT=0
  CK=$D/$job/ckpt/iter$IT/ckpt_last.pt
  [ -f $D/$job/ckpt/iter$IT/DONE ] || { echo "skip $job: not trained"; continue; }
  [ -f $D/markers/test_${job}_hard_perturb ] && { echo "skip $job: hard_perturb already evaluated"; continue; }
  date -u > $D/markers/test_${job}_hard_perturb.started
  flock $D/eval.lock $PY -m learn.evaluate --policy learned --ckpt $CK --task $TASK --condition hard_perturb \
    --seed-start 100000 --num-episodes 100 --num-workers ${NW:-3} --name $NAME --method $M \
    --notes "TEST seeds 100000-100099 under the held-out hard_perturb condition (PerturbConfig.hard(), eval-only), evaluated once after the training was frozen; same final checkpoint ($CK) and recipe as the $M nominal/real_perturb records (see their notes)." \
    >> $D/logs/hard_evals.log 2>&1 && touch $D/markers/test_${job}_hard_perturb
  grep -h "\[eval\] $M $TASK/" $D/logs/hard_evals.log | tail -1
done
