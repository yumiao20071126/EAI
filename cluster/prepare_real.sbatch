#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --job-name=eai-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --array=0-2
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%A_%a.log
set -eo pipefail
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source "$HOME/.venvs/eai-track1/bin/activate"
set -u
umask 077
tasks=(lift stack sort)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
archive="$HOME/storage/eai-track1/$(basename "$PWD")/dataset.zip"
# Upload can still be in flight when these CPU jobs enter the queue.
for i in {1..120}; do
    if [[ -f "$archive" && $(stat -Lc %s "$archive") == 870304280 ]]; then break; fi
    sleep 10
done
echo "a5fdbe5774d60cdd3e1e1791410e44f163126ab122407b45e706768b72ad71b8  $archive" | sha256sum -c -
run_id="${TRACK1_RUN_ID:-joint-path-v2}"
[[ "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 2
if [[ "${TRACK1_CALIBRATED:-0}" = 1 ]]; then
    [[ "$run_id" != joint-path-v2 ]] || exit 2
    srun python -m cluster.real_profile "$archive" "$PWD/work/$run_id/$task/profiles" --tasks "$task"
    srun python -m cluster.audit_resets "$PWD/work/$run_id/$task/profiles" --tasks "$task" \
        --output "$PWD/work/$run_id/$task/reset_audit.json"
fi
srun python -m cluster.prepare_real "$archive" "$task" "$PWD/work/$run_id/$task/real"
