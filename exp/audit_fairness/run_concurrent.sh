#!/bin/bash
# Mesh-surface arm clearance on the 7 "concurrent" sort test layouts (green >= 8 cm left of red), all methods/conditions.
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
S=100012,100053,100070,100078,100082,100083,100096
P=".venv/bin/python exp/audit_fairness/refine_clearance.py --task sort --workers 6 --seed-list $S"
for c in nominal real_perturb hard_perturb; do
  $P --method rule_based --condition $c --tag conc_sort_rule_based_$c
  $P --method rule_based_front --condition $c --tag conc_sort_rule_based_front_$c
  $P --method teacher --condition $c --tag conc_sort_teacher_$c
  $P --method student --ckpt exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt --condition $c --tag conc_sort_bc_dagger_$c
  $P --method student --ckpt exp/exp_push/sort_b/ckpt/iter5/ckpt_last.pt --condition $c --tag conc_sort_bc_dagger_explore_$c
done
echo CONC_DONE
