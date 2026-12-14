#!/bin/bash
# Fairness-audit rollouts on test seeds 100000-100029 (analysis only; outputs in exp/audit_fairness/out, never results/).
# Cells run sequentially, each with <= 6 env workers.
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=.venv/bin/python
R="$PY exp/audit_fairness/audit_rollout.py --seeds 100000:100030 --workers 6"
SORT_BCD=exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt
SORT_EXP=exp/exp_push/sort_b/ckpt/iter5/ckpt_last.pt
LIFT_BCD=exp/exp_lift/main/ckpt/iter6/ckpt_last.pt
LIFT_EXP=exp/exp_push/lift_b/ckpt/iter2/ckpt_last.pt
STACK_BCD=exp/exp_stack/main/ckpt/iter6/ckpt_last.pt
STACK_EXP=exp/exp_push/stack_a/ckpt/iter6/ckpt_last.pt
for c in nominal real_perturb hard_perturb; do
  $R --method student --ckpt $SORT_BCD --task sort --condition $c --tag sort_bc_dagger_$c
  $R --method student --ckpt $SORT_EXP --task sort --condition $c --tag sort_bc_dagger_explore_$c
  $R --method rule_based --task sort --condition $c --tag sort_rule_based_$c
  $R --method rule_based_front --task sort --condition $c --tag sort_rule_based_front_$c
  $R --method teacher --task sort --condition $c --tag sort_teacher_$c
done
for c in nominal real_perturb hard_perturb; do
  $R --method student --ckpt $LIFT_BCD --n-exec 1 --task lift --condition $c --tag lift_bc_dagger_$c
  $R --method student --ckpt $LIFT_EXP --task lift --condition $c --tag lift_bc_dagger_explore_$c
  $R --method rule_based --task lift --condition $c --tag lift_rule_based_$c
  $R --method rule_based_front --task lift --condition $c --tag lift_rule_based_front_$c
  $R --method student --ckpt $STACK_BCD --task stack --condition $c --tag stack_bc_dagger_$c
  $R --method student --ckpt $STACK_EXP --task stack --condition $c --tag stack_bc_dagger_explore_$c
  $R --method rule_based --task stack --condition $c --tag stack_rule_based_$c
  $R --method rule_based_front --task stack --condition $c --tag stack_rule_based_front_$c
done
echo MATRIX_DONE
