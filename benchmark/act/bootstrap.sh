#!/usr/bin/env bash
set -euo pipefail
cd /workspace/standard_act
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
command -v uv >/dev/null || python -m pip install -q uv
mkdir -p /workspace/mechanism logs cfg
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -qq -y libegl1 libgl1 libgles2 rsync; bash code/public_runtime.sh; lib=/opt/aktok_recovery_sim/LIBERO/libero/libero; printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\nassets: %s/assets\ndatasets: /opt/aktok_recovery_sim/LIBERO\n' "$lib" "$lib" "$lib" "$lib" >cfg/config.yaml; touch sim.ready) >logs/sim_setup.log 2>&1 &
uv venv --python "$(command -v python)" --system-site-packages /opt/standard-act
p=/opt/standard-act/bin/python
uv pip install --python "$p" --no-deps lerobot==0.3.3
uv pip install --python "$p" draccus==0.10.0 einops diffusers==0.33.1 pyserial deepdiff 'huggingface_hub<1' gymnasium termcolor pyarrow av pillow opencv-python-headless safetensors packaging 'datasets>=3,<4' grpcio protobuf jsonlines imageio wandb
"$p" -u code/fetch.py source/episodes.json >logs/fetch.log 2>&1
"$p" -u code/prep.py >logs/prepare.log 2>&1
wait
