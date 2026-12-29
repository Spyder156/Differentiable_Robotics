#!/usr/bin/env bash
# Build from public packages when transferring the portable simulator is bandwidth limited.
set -euo pipefail
cd /workspace/mechanism
rt=/opt/aktok_recovery_sim
mkdir -p "$rt"
export UV_LINK_MODE=hardlink
uv python install 3.8.20
uv venv --python 3.8.20 "$rt/venv"
uv pip install --python "$rt/venv" 'setuptools<69' wheel
uv pip install --python "$rt/venv" --index-url https://download.pytorch.org/whl/cpu 'torch==1.11.0+cpu' 'torchvision==0.12.0+cpu'
uv pip install --python "$rt/venv" 'numba==0.53.1' 'numpy==1.22.4' 'scipy==1.10.1' 'pillow==10.4.0' 'mujoco==3.2.3' 'robosuite==1.4.1' 'gym==0.25.2' 'easydict==1.9' 'bddl==1.0.1' 'robomimic==0.2.0' 'h5py==3.11.0' 'opencv-python==4.6.0.66' 'future==0.18.2' 'cloudpickle==2.1.0' 'matplotlib==3.5.3'
curl --fail --location --retry 3 https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/tar.gz/8f1084e3132a39270c3a13ebe37270a43ece2a01 -o "$rt/libero.tar.gz"
mkdir -p "$rt/LIBERO"
tar -xzf "$rt/libero.tar.gz" --strip-components=1 -C "$rt/LIBERO"
touch public.ready
