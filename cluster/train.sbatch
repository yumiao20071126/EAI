#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --array=0-2%2
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.log
set -eo pipefail
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source "$HOME/.venvs/eai-track1/bin/activate"
set -u
umask 077
tasks=(lift stack sort)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
stage="${1:?expected training or benchmark stage}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TRACK1_REQUIRE_GPU_RENDER=1
export MPLCONFIGDIR="$PWD/work/mpl-$SLURM_JOB_ID"
export PYTHONDONTWRITEBYTECODE=1
out="$HOME/storage/eai-track1/$(basename "$PWD")/results"
mkdir -p "$MPLCONFIGDIR"
hostname
case "$stage" in
    repair-dagger1|repair-ik) entry=cluster.sort_repair ;;
    sim|real|mixed) entry=cluster.train_suite ;;
    *) entry=cluster.final_stage ;;
esac
srun python -m "$entry" "$stage" "$task" "$PWD/work" "$out"
