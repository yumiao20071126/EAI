#!/bin/bash
# Refined (mesh-surface) arm clearance for every sort episode flagged with hull distance < 1 cm (test seeds 100000-100029).
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
P=".venv/bin/python exp/audit_fairness/refine_clearance.py --task sort --workers 6"
$P --method rule_based --condition nominal --seed-list 100008,100012 --tag refine_sort_rule_based_nominal
$P --method rule_based --condition real_perturb --seed-list 100012 --tag refine_sort_rule_based_real_perturb
$P --method rule_based --condition hard_perturb --seed-list 100010,100012 --tag refine_sort_rule_based_hard_perturb
$P --method rule_based_front --condition nominal --seed-list 100012,100024 --tag refine_sort_rule_based_front_nominal
$P --method rule_based_front --condition real_perturb --seed-list 100012,100025 --tag refine_sort_rule_based_front_real_perturb
$P --method rule_based_front --condition hard_perturb --seed-list 100010,100012,100025 --tag refine_sort_rule_based_front_hard_perturb
$P --method teacher --condition nominal --seed-list 100012 --tag refine_sort_teacher_nominal
$P --method teacher --condition real_perturb --seed-list 100012 --tag refine_sort_teacher_real_perturb
$P --method teacher --condition hard_perturb --seed-list 100012 --tag refine_sort_teacher_hard_perturb
$P --method student --ckpt exp/exp_push/sort_b/ckpt/iter5/ckpt_last.pt --condition hard_perturb --seed-list 100025 --tag refine_sort_bc_dagger_explore_hard_perturb
echo REFINE_DONE
