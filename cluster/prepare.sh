#!/usr/bin/env bash
# Run on llm-head. Installs additions only in a personal virtual environment.
set -eo pipefail
source /etc/profile.d/llm-conda.sh
conda activate llmenv
envdir="$HOME/.venvs/eai-track1"
if [[ ! -e "$envdir" ]]; then
    python -m venv --system-site-packages "$envdir"
fi
test -f "$envdir/pyvenv.cfg"
packages=(mujoco==4.0.1 opencv-python-headless==4.11.0.86 'gymnasium>=1,<2'
          'scipy>=1.12' 'av>=14' tyro==0.9.35 'numpy==2.5.3')
# Keep the mirror choice local to this installation, not in the user's pip config.
installed=false
for mirror in https://mirrors.ustc.edu.cn/pypi/simple/ https://pypi.tuna.tsinghua.edu.cn/simple/; do
    if [[ -x "$HOME/.local/bin/uv" ]]; then
        installer=("$HOME/.local/bin/uv" pip install --python "$envdir/bin/python")
    else
        installer=("$envdir/bin/python" -m pip install)
    fi
    if "${installer[@]}" --index-url "$mirror" --only-binary=:all: "${packages[@]}"; then
        installed=true
        break
    fi
done
[[ "$installed" = true ]]
"$envdir/bin/python" -c 'from importlib import metadata; print({k:metadata.version(k) for k in ("torch","mujoco","opencv-python-headless","gymnasium","scipy","av","tyro","pyarrow")})'
