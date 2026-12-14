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
stage="${1:?expected sim, real, or mixed}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MPLCONFIGDIR="$PWD/work/mpl-$SLURM_JOB_ID"
export PYTHONDONTWRITEBYTECODE=1
out="$HOME/storage/eai-track1/$(basename "$PWD")/results"
mkdir -p "$out/$task" "$MPLCONFIGDIR"
hostname
srun python -m cluster.train_suite "$stage" "$task" "$PWD/work" "$out"
