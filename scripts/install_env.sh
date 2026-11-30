#!/usr/bin/env bash
# Create a forecast environment with the versions pinned in requirements.lock.txt.
#
#   scripts/install_env.sh VENV [cu132|cpu]
#
# PyTorch 2.15.0 comes from the PyTorch index of the given build (default cu132: CUDA 13.2, NVIDIA driver 580 or
# later); the other packages from PyPI at the locked versions; then this checkout. PYTHON selects the interpreter
# (3.11 or 3.12; default python3).
set -euo pipefail
venv=${1:?usage: scripts/install_env.sh VENV [cu132|cpu]}
build=${2:-cu132}
root=$(cd "$(dirname "$0")/.." && pwd)
"${PYTHON:-python3}" -m venv "$venv"
pip=("$venv/bin/python" -m pip --disable-pip-version-check --no-cache-dir)
"${pip[@]}" install -q torch==2.15.0 --index-url "https://download.pytorch.org/whl/$build"
"${pip[@]}" install -q -r "$root/requirements.lock.txt"
"${pip[@]}" install -q --no-deps "$root"
"$venv/bin/python" -c "import torch, ufs_mpas_ccpp; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
