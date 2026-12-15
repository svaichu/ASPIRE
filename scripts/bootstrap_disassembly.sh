#!/usr/bin/env bash
# The shared uv configuration forces MuJoCo 3.3 for other simulators.
set -euo pipefail
cd "$(dirname "$0")/.."
env_dir="${CAP_HARNESS_VENV_ROOT:-$PWD}/.venv-disassembly"
if [[ ! -x "$env_dir/bin/python" ]]; then
    uv venv --python 3.12 "$env_dir"
fi
uv pip install --no-config --python "$env_dir/bin/python" -e '.[disassembly]' \
    'numpy==1.26.4' 'scipy<1.18'
"$env_dir/bin/python" -c 'import mujoco; print("Disassembly MuJoCo", mujoco.__version__)'
