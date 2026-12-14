#!/bin/bash
# Auditor reproduction driver: 3 tasks x {bc_dagger student, rule_based, rule_based_front} x {nominal, real_perturb}
# on test seeds 100000-100029, own episode loop (repro_eval.py), <= 6 env workers, cells run sequentially.
# Usage: run_all.sh main|gpu|threads
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
R=exp/audit_repro/repro_eval.py
C=exp/audit_repro/cells
mkdir -p $C exp/audit_repro/logs
SEEDS=100000:100030
declare -A CK=( [lift]=exp/exp_lift/main/ckpt/iter6/ckpt_last.pt [stack]=exp/exp_stack/main/ckpt/iter6/ckpt_last.pt [sort]=exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt )
declare -A NX=( [lift]="--n-exec 1" [stack]="" [sort]="" )   # as recorded: lift n_exec 1, stack/sort ckpt default (2)
MODE=${1:-main}
if [ "$MODE" = main ]; then
  for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --method student --ckpt ${CK[$t]} ${NX[$t]} --task $t --condition $c --seeds $SEEDS --workers 6 \
       --device cpu --threads 1 --out $C/student_cpu_${t}_${c}.json --label bc_dagger_repro
  done; done
  for m in rule_based rule_based_front; do for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --method $m --task $t --condition $c --seeds $SEEDS --workers 6 --out $C/${m}_${t}_${c}.json --label ${m}_repro
  done; done; done
elif [ "$MODE" = gpu ]; then   # closed loop with GPU inference, CPU network evaluated in shadow (not executed)
  for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --method student --ckpt ${CK[$t]} ${NX[$t]} --task $t --condition $c --seeds $SEEDS --workers 4 \
       --device cuda --shadow-device cpu --threads 1 --out $C/student_gpu_${t}_${c}.json --label bc_dagger_repro_gpu
  done; done
elif [ "$MODE" = threads ]; then   # CPU inference with 4 torch threads per worker (thread-count sensitivity)
  for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --method student --ckpt ${CK[$t]} ${NX[$t]} --task $t --condition $c --seeds $SEEDS --workers 2 \
       --device cpu --threads 4 --out $C/student_cpu4t_${t}_${c}.json --label bc_dagger_repro_cpu4threads
  done; done
elif [ "$MODE" = rerun ]; then   # second identical CPU run (run-to-run determinism of the same invocation)
  for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --method student --ckpt ${CK[$t]} ${NX[$t]} --task $t --condition $c --seeds $SEEDS --workers 6 \
       --device cpu --threads 1 --out $C/student_cpu_rerun_${t}_${c}.json --label bc_dagger_repro_rerun
  done; done
elif [ "$MODE" = explore ]; then   # exp_push's alternative student (bc_dagger_explore), recorded as ckpt default n_exec
  declare -A CKX=( [lift]=exp/exp_push/lift_b/ckpt/iter2/ckpt_last.pt [stack]=exp/exp_push/stack_a/ckpt/iter6/ckpt_last.pt [sort]=exp/exp_push/sort_b/ckpt/iter5/ckpt_last.pt )
  for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --method student --ckpt ${CKX[$t]} --task $t --condition $c --seeds $SEEDS --workers 6 \
       --device cpu --threads 1 --out $C/explore_cpu_${t}_${c}.json --label bc_dagger_explore_repro
  done; done
elif [ "$MODE" = cpu4t100 ]; then   # supplementary: CPU, 4 torch threads/worker, all 100 test seeds
  for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --method student --ckpt ${CK[$t]} ${NX[$t]} --task $t --condition $c --seeds 100000:100100 --workers 2 \
       --device cpu --threads 4 --out $C/full100_student_cpu4t_${t}_${c}.json --label bc_dagger_repro_cpu4t_100
  done; done
elif [ "$MODE" = gpu100 ]; then   # supplementary: GPU inference on all 100 test seeds (numeric-chaos sensitivity)
  for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --method student --ckpt ${CK[$t]} ${NX[$t]} --task $t --condition $c --seeds 100000:100100 --workers 4 \
       --device cuda --threads 1 --out $C/full100_student_gpu_${t}_${c}.json --label bc_dagger_repro_gpu_100
  done; done
elif [ "$MODE" = full100 ]; then   # supplementary: main students on all 100 test seeds (nominal, real_perturb)
  for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --method student --ckpt ${CK[$t]} ${NX[$t]} --task $t --condition $c --seeds 100000:100100 --workers 6 \
       --device cpu --threads 1 --out $C/full100_student_cpu_${t}_${c}.json --label bc_dagger_repro_100
  done; done
fi
echo "RUN_ALL_DONE $MODE $(date -u +%H:%M:%S)"
