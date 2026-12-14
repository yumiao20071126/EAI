#!/bin/bash
# AUDIT re-run (verification only, NOT a result): deterministic re-run of the round-2 sort students' confirmatory
# episodes with the same evaluator + proximity hooks as the official run (confirm_eval run_learned.py, CPU, 1 thread
# per worker, n_exec = ckpt default 2), outputs ONLY under exp/audit_r2_protocol/rerun/. <= 6 env workers.
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
PY=/home/qhhu/yushi/proj/.venv/bin/python
O=/home/qhhu/yushi/proj/exp/audit_r2_protocol/rerun
declare -A CK=([bc_dagger_v2]=exp/r2_sort/seed0/ckpt/iter6/ckpt_last.pt [bc_v2]=exp/r2_sort/seed0/ckpt/iter0/ckpt_last.pt [bc_dagger_v2_seed1]=exp/r2_sort/seed1/ckpt/iter6/ckpt_last.pt)
for m in bc_dagger_v2 bc_dagger_v2_seed1 bc_v2; do
  for c in nominal real_perturb hard_perturb; do
    echo "[audit-rerun] $(date -u +%T) start $m $c"
    PROX_DIR=$O/prox/${m}_sort_${c} $PY exp/confirm_eval/tools/run_learned.py --policy learned --ckpt /home/qhhu/yushi/proj/${CK[$m]} \
      --task sort --condition $c --seed-start 100100 --num-episodes 100 --num-workers 6 \
      --out-json $O/sort_rerun.json --method $m --notes "AUDIT re-run for verification only (not a result)" > $O/logs/${m}_${c}.log 2>&1
    echo "[audit-rerun] $(date -u +%T) end $m $c rc=$? $(tail -1 $O/logs/${m}_${c}.log | cut -c1-120)"
  done
done
echo "[audit-rerun] ALL DONE $(date -u +%T)"
