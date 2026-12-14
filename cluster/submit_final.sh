#!/usr/bin/env bash
# Invoke once in an isolated checkout after a successful render_probe.sbatch.
set -euo pipefail
umask 077
probe="${1:?expected successful render probe job number}"
[[ "$probe" =~ ^[0-9]+$ ]]
case "${2:-baseline}" in
    baseline) export TRACK1_CALIBRATED=0 ;;
    calibrated)
        export TRACK1_CALIBRATED=1
        export TRACK1_RUN_ID="${TRACK1_RUN_ID:-real-start-v1}"
        [[ "$TRACK1_RUN_ID" != joint-path-v2 ]] || exit 2
        ;;
    *) exit 2 ;;
esac
[[ "${TRACK1_RUN_ID:-joint-path-v2}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 2
grep -qx EAI_RENDER_PROBE_OK "logs/eai-gl-check-$probe.log"
test -r robot_console/scripts/robot_console.py
test -s "$HOME/storage/eai-track1/$(basename "$PWD")/dataset.zip"
test ! -e submitted.tsv || { echo "Existing submission, inspect submitted.tsv first" >&2; exit 1; }

submit_stage() {
    local name="$1" hours="$2" parents="${3:-}" concurrent="${4:-2}"
    local -a args=(--parsable --job-name="eai-$name" --array="0-2%$concurrent" --time="$hours:00:00")
    if [[ -n "$parents" ]]; then
        args+=(--dependency="aftercorr:$parents" --kill-on-invalid-dep=yes)
    fi
    job=$(sbatch "${args[@]}" cluster/train.sbatch "$name")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    printf '%s\t%s\t%s\n' "$name" "$job" "$parents" | tee -a submitted.tsv
}

prep=$(sbatch --parsable cluster/prepare_real.sbatch)
prep=${prep%%;*}
[[ "$prep" =~ ^[0-9]+$ ]]
printf 'prepare\t%s\t\n' "$prep" | tee -a submitted.tsv
if [[ "$TRACK1_CALIBRATED" = 1 ]]; then
    # No duplicate real-only, plain simulation or IK runs. Each task waits
    # for its own bank of training poses and layouts.
    submit_stage servo144 4 "$prep"
    servo=$job
else
    submit_stage real144 2 "$prep"
    real=$job
    submit_stage servo144 4
    servo=$job
    submit_stage plain 4
    plain=$job
fi
submit_stage dagger1 4 "$servo"
first=$job
submit_stage dagger2 4 "$first"
second=$job
submit_stage mixed144 2 "$second:$prep"
mixed=$job
submit_stage finetune144 2 "$second:$prep"
finetune=$job
# Benchmark failures must not invalidate training or block independent comparisons.
if [[ "$TRACK1_CALIBRATED" = 0 ]]; then
    submit_stage eval-real144 4 "$real" 1
    submit_stage eval-sim96 4 "$plain:$prep" 1
    submit_stage eval-sim144 4 "$plain:$prep" 1
    submit_stage ik 4 "" 1
fi
submit_stage eval-servo144 4 "$servo:$prep" 1
submit_stage eval-dagger2 4 "$second:$prep" 1
submit_stage eval-mixed144 4 "$mixed" 1
submit_stage eval-finetune144 4 "$finetune" 1
submit_stage hybrid 4 "$mixed" 1
