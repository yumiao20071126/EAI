#!/usr/bin/env bash
# Run once, from the frozen export built with pack_sort_repair.py.
set -euo pipefail
umask 077
export TRACK1_ORIGINAL="${1:?expected original first-round directory}"
export TRACK1_RUN_ID=sort-repair-v1 TRACK1_CALIBRATED=0
test -f BASE_REVISION && cmp BASE_REVISION "$TRACK1_ORIGINAL/REVISION"
test "$(pwd -P)" != "$(cd "$TRACK1_ORIGINAL" && pwd -P)"
test -s "$TRACK1_ORIGINAL/work/joint-path-v2/sort/models/servo144/ckpt_last.pt"
test -s robot_console/scripts/robot_console.py
mkdir -p logs
# Atomic reservation also protects against an interrupted or duplicate submission.
(set -o noclobber; : > submitted.tsv)
submit_sort_stage() {
    local stage="$1" hours="$2" parent="${3:-}"
    local -a args=(--parsable --job-name="eai-sort-$stage" --array=2 --time="$hours:00:00")
    if [[ -n "$parent" ]]; then
        args+=(--dependency="afterok:$parent" --kill-on-invalid-dep=yes)
    fi
    job=$(sbatch "${args[@]}" cluster/train.sbatch "$stage")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    printf '%s\t%s\t%s\n' "$stage" "$job" "$parent" | tee -a submitted.tsv
}
submit_sort_stage repair-dagger1 4
first=$job
submit_sort_stage repair-ik 3
submit_sort_stage dagger2 4 "$first"
second=$job
submit_sort_stage mixed144 2 "$second"
mixed=$job
submit_sort_stage finetune144 2 "$second"
tuned=$job
submit_sort_stage eval-dagger2 4 "$second"
submit_sort_stage eval-mixed144 4 "$mixed"
submit_sort_stage eval-finetune144 4 "$tuned"
submit_sort_stage hybrid 4 "$mixed"
