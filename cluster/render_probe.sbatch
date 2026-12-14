#!/usr/bin/env bash
#SBATCH --job-name=eai-gl-check
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x-%j.log
# Usage: sbatch cluster/render_probe.sbatch <existing-real144-results-root>
set -eo pipefail
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source "$HOME/.venvs/eai-track1/bin/activate"
set -u
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
source_models="${1:?Supply the archived real144 results directory}"
probe="$PWD/work/probe-$SLURM_JOB_ID"
mkdir -p "$probe"
hostname
srun python -m cluster.probe
for task in lift sort stack; do
    ckpt="$source_models/$task/real144/ckpt_last.pt"
    test -s "$ckpt"
    # Identical rendering and spawned CUDA worker as in final benchmarks.
    # Exercise episode resets on the two jobs that previously timed out.
    count=2
    if [[ "$task" = stack ]]; then count=1; fi
    srun python -m cluster.rollout "$task" "$ckpt" "$probe/$task" --method probe \
        --conditions nominal --start 50043 --count "$count"
done
# Check the course adapter on a virtual arm, without opening any robot ports.
mkdir -p "$probe/weights/lift"
ln -s "$source_models/lift/real144/ckpt_last.pt" "$probe/weights/lift/ckpt_last.pt"
TRACK1_POLICY=hybrid TRACK1_CKPT_DIR="$probe/weights" \
    srun python -m sim2real.validate --console robot_console --tasks lift --condition real --seeds 41
python - "$probe" <<'PY'
import json
import sys
from pathlib import Path
for task, n in (("lift", 2), ("sort", 2), ("stack", 1)):
    result = json.loads((Path(sys.argv[1]) / task / "nominal.json").read_text())
    rows = result["per_episode"]
    if (result["device"] != "cuda:0" or len(rows) != n or
            [r["seed"] for r in rows] != list(range(50043, 50043 + n)) or
            not all(r["steps"] > 0 and (r["success"] or r["timeout"]) for r in rows)):
        raise RuntimeError(f"Invalid GPU probe results for {task}")
    print(task, "frames", sum(r["steps"] for r in rows), "seconds", sum(r["seconds"] for r in rows))
print("EAI_RENDER_PROBE_OK")
PY
