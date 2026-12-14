#!/usr/bin/env bash
#SBATCH --job-name=eai-ik-check
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=eai-ik-check-%j.log

# Submit from the project root, with the trusted course console extracted.
set -eo pipefail
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source "$HOME/.venvs/eai-track1/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
test -f track1_robot_console/scripts/policy_adapter.py
hostname
srun python -m pytest -q tests/test_visual_ik.py
srun python -m cluster.probe
srun python -m sim2real.validate --console track1_robot_console --seeds 41 --condition real
echo "EAI_PROBE_OK"
