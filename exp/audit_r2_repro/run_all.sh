#!/bin/bash
# Round-2 reproduction auditor driver. Own episode loop (r2_repro_eval.py), <= 6 env workers, one cell at a time.
# main: {bc_dagger_v2, bc_dagger_v2_seed1, rule_based, rule_based_front} x {lift, stack, sort} x {nominal, real_perturb}
#       on confirmatory seeds 100100-100129 (30 per cell); students on CPU, 1 torch thread per worker, n_exec 2.
# Usage: run_all.sh main | <other modes added below>
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
R=exp/audit_r2_repro/r2_repro_eval.py
C=exp/audit_r2_repro/cells
mkdir -p $C
SEEDS=${SEEDS:-100100:100130}
declare -A CK0=( [lift]=exp/r2_lift/s0/ckpt/iter6/ckpt_last.pt [stack]=exp/r2_stack/seed0/ckpt/iter6/ckpt_last.pt [sort]=exp/r2_sort/seed0/ckpt/iter6/ckpt_last.pt )
declare -A CK1=( [lift]=exp/r2_lift/s1/ckpt/iter6/ckpt_last.pt [stack]=exp/r2_stack/seed1/ckpt/iter6/ckpt_last.pt [sort]=exp/r2_sort/seed1/ckpt/iter6/ckpt_last.pt )
MODE=${1:-main}
echo "[driver] $(date -u +%H:%M:%S) mode $MODE seeds $SEEDS"
if [ "$MODE" = main ]; then
  for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --kind student --ckpt ${CK0[$t]} --n-exec 2 --task $t --condition $c --seeds $SEEDS --workers 6 \
       --device cpu --threads 1 --out $C/bc_dagger_v2_${t}_${c}.json --label bc_dagger_v2_repro
    $PY $R --kind student --ckpt ${CK1[$t]} --n-exec 2 --task $t --condition $c --seeds $SEEDS --workers 6 \
       --device cpu --threads 1 --out $C/bc_dagger_v2_seed1_${t}_${c}.json --label bc_dagger_v2_seed1_repro
  done; done
  for m in rule_based rule_based_front; do for t in lift stack sort; do for c in nominal real_perturb; do
    $PY $R --kind $m --task $t --condition $c --seeds $SEEDS --workers 6 --out $C/${m}_${t}_${c}.json --label ${m}_repro
  done; done; done
elif [ "$MODE" = full100 ]; then   # supplementary: every round-2 confirmatory cell on all 100 seeds (CPU, 1 thread)
  declare -A CKB=( [lift]=exp/r2_lift/s0/ckpt/iter0/ckpt_last.pt [stack]=exp/r2_stack/seed0/ckpt/iter0/ckpt_last.pt [sort]=exp/r2_sort/seed0/ckpt/iter0/ckpt_last.pt )
  for t in lift stack sort; do for c in nominal real_perturb hard_perturb; do
    $PY $R --kind student --ckpt ${CK0[$t]} --n-exec 2 --task $t --condition $c --seeds 100100:100200 --workers 6 \
       --device cpu --threads 1 --out $C/full100_bc_dagger_v2_${t}_${c}.json --label bc_dagger_v2_repro
    $PY $R --kind student --ckpt ${CK1[$t]} --n-exec 2 --task $t --condition $c --seeds 100100:100200 --workers 6 \
       --device cpu --threads 1 --out $C/full100_bc_dagger_v2_seed1_${t}_${c}.json --label bc_dagger_v2_seed1_repro
    $PY $R --kind student --ckpt ${CKB[$t]} --n-exec 2 --task $t --condition $c --seeds 100100:100200 --workers 6 \
       --device cpu --threads 1 --out $C/full100_bc_v2_${t}_${c}.json --label bc_v2_repro
  done; done
elif [ "$MODE" = gpu100 ]; then    # supplementary: numerics sensitivity, GPU inference, final students, all 100 seeds
  for t in lift stack sort; do for c in nominal real_perturb hard_perturb; do
    $PY $R --kind student --ckpt ${CK0[$t]} --n-exec 2 --task $t --condition $c --seeds 100100:100200 --workers 6 \
       --device cuda --threads 1 --out $C/gpu_bc_dagger_v2_${t}_${c}.json --label bc_dagger_v2_gpu_repro
    $PY $R --kind student --ckpt ${CK1[$t]} --n-exec 2 --task $t --condition $c --seeds 100100:100200 --workers 6 \
       --device cuda --threads 1 --out $C/gpu_bc_dagger_v2_seed1_${t}_${c}.json --label bc_dagger_v2_seed1_gpu_repro
  done; done
fi
echo "[driver] $(date -u +%H:%M:%S) mode $MODE done"
