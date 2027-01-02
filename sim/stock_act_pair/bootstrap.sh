#!/usr/bin/env bash
set -euo pipefail
cd /workspace/stock_act_pair
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
command -v uv >/dev/null || python -m pip install -q uv
mkdir -p /workspace/mechanism logs models cfg
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libgles2 && touch egl.ready) >logs/egl.log 2>&1 &
( bash code/public_runtime.sh; lib=/opt/aktok_recovery_sim/LIBERO/libero/libero; printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\nassets: %s/assets\ndatasets: /opt/aktok_recovery_sim/LIBERO\n' "$lib" "$lib" "$lib" "$lib" >cfg/config.yaml; touch sim.ready ) >logs/simulator.log 2>&1 &
uv venv --python "$(command -v python)" --system-site-packages /opt/stock-actor
p=/opt/stock-actor/bin/python
uv pip install --python "$p" --no-deps lerobot==0.3.3
uv pip install --python "$p" 'draccus==0.10.0' einops 'diffusers==0.33.1' pyserial deepdiff 'huggingface_hub<1' gymnasium 'datasets>=3,<4' grpcio protobuf pynput jsonlines wandb imageio termcolor pyarrow av pillow opencv-python-headless safetensors packaging
"$p" -u code/prepare_public.py source/episodes.json >logs/acquire.log 2>&1
"$p" -u code/data.py source "$PWD" >logs/decode.log 2>&1
"$p" -c "import sys;sys.path.insert(0,'code');from network import factory; import torch;assert torch.cuda.is_available();print(type(factory('cuda')))"
touch data.ready
wait
