#!/usr/bin/env bash
# Run once in a fresh experiment directory on llm-head.
set -euo pipefail
umask 077
mkdir -p logs
test ! -e submitted.tsv || { echo "Existing submission, check submitted.tsv"; exit 1; }
submit() {
    local label=$1
    shift
    job=$(sbatch --parsable "$@")
    job=${job%%;*}
    printf '%s\t%s\n' "$label" "$job" | tee -a submitted.tsv
}
submit sim --job-name=eai-sim cluster/train.sbatch sim
sim=$job
submit prepare --begin=now+8minutes cluster/prepare_real.sbatch
prep=$job
submit real --job-name=eai-real --dependency="aftercorr:$prep" --kill-on-invalid-dep=yes --time=01:30:00 cluster/train.sbatch real
submit mixed --job-name=eai-mixed --dependency="aftercorr:$sim:$prep" --kill-on-invalid-dep=yes --time=01:30:00 cluster/train.sbatch mixed
