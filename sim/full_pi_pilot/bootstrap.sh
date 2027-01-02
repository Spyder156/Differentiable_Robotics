#!/usr/bin/env bash
set -euo pipefail
cd /workspace/full_pi_pilot
export GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=hardlink
command -v uv >/dev/null || python -m pip install --no-cache-dir uv==0.14.0
mkdir -p source/parquet source/meta /workspace/mechanism logs outputs
export OPENPI_DATA_HOME="$PWD/assets/openpi-cache"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >gpu.txt
uv venv --allow-existing --python /usr/bin/python3 /opt/full_pi_source >logs/source_setup.log 2>&1
uv pip install --python /opt/full_pi_source pyarrow >>logs/source_setup.log 2>&1
( until [[ -s source/episodes.json ]]; do sleep 3; done
  /opt/full_pi_source/bin/python -u code/prepare.py >logs/source.log 2>&1 ) &
source_pid=$!
( apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -qq -y libegl1 libgl1 libgles2 rsync ffmpeg >logs/system_runtime.log
  bash code/public_runtime.sh >logs/libero.log 2>&1 ) &
sim_pid=$!
bash code/install_openpi.sh
wait "$source_pid"
wait "$sim_pid"
touch public.ready
