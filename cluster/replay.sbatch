#!/usr/bin/env bash
#SBATCH --job-name=eai-replay
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%A_%a.log
set -eo pipefail
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source "$HOME/.venvs/eai-track1/bin/activate"
set -u
umask 077
tasks=(lift stack sort)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
mode="${1:-raw}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 TRACK1_REQUIRE_GPU_RENDER=1
root="$HOME/storage/eai-track1"
run_id="${TRACK1_RUN_ID:-joint-path-v2}"
[[ "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 2
[[ "$mode" = raw || "$mode" = hybrid ]] || exit 2
checkpoints="${TRACK1_MODELS:-$root/$(basename "$PWD")/results/$run_id}"
ckpt="$checkpoints/$task/real144/ckpt_last.pt"
test -s "$ckpt"
out="$root/$(basename "$PWD")/results/$run_id/$task/real144-$mode"
for cond in nominal real_perturb hard_perturb; do
    completed=0
    for try in 1 2; do
        if srun python -m cluster.rollout "$task" "$ckpt" "$out" --method real144 --mode "$mode" --conditions "$cond" --cpu-policy; then
            completed=1
            break
        fi
    done
    test "$completed" = 1
done
echo "EAI_REPLAY_OK $task $mode"
