#!/bin/bash
# confirm_eval: confirmatory TEST evaluation (seeds 100100-100199) of every frozen round-1 method, each model x condition
# EXACTLY ONCE (guarded by markers/<method>_<task>_<cond>.{started,done}; a started-but-not-done cell is never re-run
# automatically). Runs the frozen round-1 code snapshot exp/confirm_eval/code_r1 through thin wrappers (tools/run_*.py)
# that only add evaluator-side arm-proximity logging for sort ($PROX_DIR). One cell at a time, 6 env workers.
#   usage: bash exp/confirm_eval/run_cells.sh <group> [...]   groups: teacher baselines students_sort students_stack
#          students_lift abl_lift abl_stack
set -u
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
D=exp/confirm_eval
T=$D/tools
R=/home/qhhu/yushi/proj/results
NW=${NW:-6}
mkdir -p $D/markers $D/logs $D/prox

pick_gpu() {  # EGL device = GPU with most free memory (as learn.common.setup_env_vars does)
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1
}

begin_cell() {  # $1 = cell id ; returns 1 if it must be skipped
  local id=$1
  if [ -f $D/markers/$id.done ]; then echo "[run_cells] $(date -u +%H:%M:%S) skip $id (done)"; return 1; fi
  if [ -f $D/markers/$id.started ]; then echo "[run_cells] $(date -u +%H:%M:%S) SKIP $id: started before but not done -> inspect manually"; return 1; fi
  date -u +%FT%T > $D/markers/$id.started
  echo "[run_cells] $(date -u +%H:%M:%S) start $id"
  return 0
}

end_cell() {  # $1 = id, $2 = exit code
  if [ "$2" -eq 0 ]; then date -u +%FT%T > $D/markers/$1.done; echo "[run_cells] $(date -u +%H:%M:%S) done $1";
  else echo "[run_cells] $(date -u +%H:%M:%S) FAILED $1 (exit $2) -> see $D/logs/$1.log"; fi
}

baseline_cell() {  # method task cond
  local M=$1 TK=$2 C=$3 id=$1_$2_$3
  begin_cell $id || return 0
  local out=$R/confirm_baseline_${M}_${TK}_${C}.json
  local PD=""; [ "$TK" = sort ] && PD=$(pwd)/$D/prox/${M}_${TK}_${C}
  MUJOCO_EGL_DEVICE_ID=$(pick_gpu) PROX_DIR=$PD $PY $T/run_baseline.py --method $M --task $TK --condition $C \
     --seeds 100100:100200 --workers $NW --out $out > $D/logs/$id.log 2>&1
  local rc=$?; [ -f $out ] || rc=99
  end_cell $id $rc; tail -n 1 $D/logs/$id.log
}

student_cell() {  # method task cond ckpt outname nexec("" = ckpt default) notes
  local M=$1 TK=$2 C=$3 CK=$4 ON=$5 NE=$6 NOTES=$7 id=$1_$2_$3
  begin_cell $id || return 0
  local EXTRA=(); [ -n "$NE" ] && EXTRA=(--n-exec $NE)
  local PD=""; [ "$TK" = sort ] && PD=$(pwd)/$D/prox/${M}_${TK}_${C}
  local out=$R/confirm_${ON}.json
  local n0=0; [ -f $out ] && n0=$($PY -c "import json;print(len(json.load(open('$out'))) if isinstance(json.load(open('$out')),list) else 1)")
  MUJOCO_EGL_DEVICE_ID=$(pick_gpu) PROX_DIR=$PD $PY $T/run_learned.py --policy learned --ckpt $(pwd)/$CK --task $TK \
     --condition $C --seed-start 100100 --num-episodes 100 --num-workers $NW --out-json $out --method $M \
     --notes "$NOTES" "${EXTRA[@]}" > $D/logs/$id.log 2>&1
  local rc=$?
  local n1=$($PY -c "import json;d=json.load(open('$out'));print(len(d) if isinstance(d,list) else 1)" 2>/dev/null || echo 0)
  [ "$n1" -eq $((n0 + 1)) ] || rc=98
  end_cell $id $rc; grep -E "^\[eval\] $M " $D/logs/$id.log | tail -n 1
}

CONDS="nominal real_perturb hard_perturb"
COMMON="CONFIRMATORY test seeds 100100-100199 (round-2 pre-registration item 3), evaluated once per condition; frozen round-1 model, unchanged checkpoint and the same execution settings as its round-1 test run (learn.evaluate, CPU inference, 1 torch thread per worker, env images 96x128 native at the checkpoint's cameras); code = byte-identical snapshot of the round-1 code (exp/confirm_eval/code_r1)."
REC="See the round-1 test record of the same method for the training recipe."

for G in "$@"; do
case $G in
teacher)
  id=privileged_expert_all_all
  if begin_cell $id; then
    PROX_DIR=$(pwd)/$D/prox/privileged_expert_sort $PY $T/run_teacher.py --seeds 100100 100200 --tasks lift stack sort \
      --conds nominal real_perturb hard_perturb --procs $NW --out $R/confirm_teacher.json > $D/logs/$id.log 2>&1
    rc=$?; [ -f $R/confirm_teacher.json ] || rc=99; end_cell $id $rc; cat $D/logs/$id.log
  fi ;;
baselines)
  for TK in sort stack lift; do for M in rule_based rule_based_front; do for C in $CONDS; do
    baseline_cell $M $TK $C
  done; done; done ;;
students_sort)
  for C in $CONDS; do
    student_cell bc_dagger sort $C exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt sort "" "$COMMON bc_dagger (sort): exp_sort cont iter7, n_exec 2 (checkpoint default). $REC"
    student_cell bc_dagger_seed1 sort $C exp/exp_sort/rep1/cont/ckpt/iter7/ckpt_last.pt sort "" "$COMMON bc_dagger_seed1 (sort): exp_sort rep1 cont iter7, n_exec 2. $REC"
    student_cell bc_dagger_seed2 sort $C exp/exp_sort/rep2/cont/ckpt/iter7/ckpt_last.pt sort "" "$COMMON bc_dagger_seed2 (sort): exp_sort rep2 cont iter7, n_exec 2. $REC"
    student_cell bc_dagger_explore sort $C exp/exp_push/sort_b/ckpt/iter5/ckpt_last.pt sort "" "$COMMON bc_dagger_explore (sort): exp_push sort_b iter5 (BEST_sort.json), n_exec 2. $REC"
    student_cell bc sort $C exp/exp_sort/main/ckpt/iter0/ckpt_last.pt sort "" "$COMMON bc (sort): exp_sort main iter0 (BC on DART demos, no DAgger), n_exec 2. $REC"
  done ;;
students_stack)
  for C in $CONDS; do
    student_cell bc_dagger stack $C exp/exp_stack/main/ckpt/iter6/ckpt_last.pt stack "" "$COMMON bc_dagger (stack): exp_stack main iter6, n_exec 2 (checkpoint default). $REC"
    student_cell bc_dagger_seed1 stack $C exp/exp_stack/seed1/ckpt/iter6/ckpt_last.pt stack "" "$COMMON bc_dagger_seed1 (stack): exp_stack seed1 iter6, n_exec 2. $REC"
    student_cell bc_dagger_seed2 stack $C exp/exp_stack/seed2/ckpt/iter6/ckpt_last.pt stack "" "$COMMON bc_dagger_seed2 (stack): exp_stack seed2 iter6, n_exec 2. $REC"
    student_cell bc_dagger_explore stack $C exp/exp_push/stack_a/ckpt/iter6/ckpt_last.pt stack "" "$COMMON bc_dagger_explore (stack): exp_push stack_a iter6 (BEST_stack.json), n_exec 2. $REC"
    student_cell bc stack $C exp/exp_stack/main/ckpt/iter0/ckpt_last.pt stack "" "$COMMON bc (stack): exp_stack main iter0 (BC on DART demos, no DAgger), n_exec 2. $REC"
  done ;;
students_lift)
  for C in $CONDS; do
    student_cell bc_dagger lift $C exp/exp_lift/main/ckpt/iter6/ckpt_last.pt lift 1 "$COMMON bc_dagger (lift): exp_lift main iter6 with n_exec 1 (as in round 1; val-selected). $REC"
    student_cell bc_dagger_seed1 lift $C exp/exp_lift/rep1/ckpt/iter6/ckpt_last.pt lift 1 "$COMMON bc_dagger_seed1 (lift): exp_lift rep1 iter6 with n_exec 1 (as in round 1). $REC"
    student_cell bc_dagger_seed2 lift $C exp/exp_lift/rep2/ckpt/iter6/ckpt_last.pt lift 1 "$COMMON bc_dagger_seed2 (lift): exp_lift rep2 iter6 with n_exec 1 (as in round 1). $REC"
    student_cell bc_dagger_explore lift $C exp/exp_push/lift_b/ckpt/iter2/ckpt_last.pt lift "" "$COMMON bc_dagger_explore (lift): exp_push lift_b iter2 (BEST_lift.json), n_exec 2. $REC"
    student_cell bc lift $C exp/exp_lift/main/ckpt/iter0/ckpt_last.pt lift "" "$COMMON bc (lift): exp_lift main iter0 (BC on DART demos, no DAgger), n_exec 2 (checkpoint default). $REC"
  done ;;
abl_lift)
  for C in $CONDS; do
    student_cell abl_full_ref lift $C exp/exp_ablation/full_ref/ckpt/iter4/ckpt_last.pt ablation "" "$COMMON abl_full_ref (lift): exp_ablation full_ref iter4, n_exec 2. $REC"
    student_cell abl_no_wrist lift $C exp/exp_ablation/no_wrist/ckpt/iter4/ckpt_last.pt ablation "" "$COMMON abl_no_wrist (lift): exp_ablation no_wrist iter4 (front camera only), n_exec 2. $REC"
    student_cell abl_bc_equal_data lift $C exp/exp_ablation/bc900/ckpt/iter0/ckpt_last.pt ablation "" "$COMMON abl_bc_equal_data (lift): exp_ablation bc900 iter0, n_exec 2. $REC"
  done ;;
abl_stack)
  for C in $CONDS; do
    student_cell abl_full_ref stack $C exp/exp_ablation/stack_full_ref/ckpt/iter4/ckpt_last.pt ablation "" "$COMMON abl_full_ref (stack): exp_ablation stack_full_ref iter4, n_exec 2. $REC"
    student_cell abl_no_wrist stack $C exp/exp_ablation/stack_no_wrist/ckpt/iter4/ckpt_last.pt ablation "" "$COMMON abl_no_wrist (stack): exp_ablation stack_no_wrist iter4 (front camera only), n_exec 2. $REC"
    student_cell abl_bc_equal_data stack $C exp/exp_ablation/stack_bc900/ckpt/iter0/ckpt_last.pt ablation "" "$COMMON abl_bc_equal_data (stack): exp_ablation stack_bc900 iter0, n_exec 2. $REC"
  done ;;
*) echo "unknown group $G" ;;
esac
done
echo "[run_cells] $(date -u +%H:%M:%S) ALL_DONE $*"
