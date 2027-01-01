#!/usr/bin/env bash
set -euo pipefail
cd /workspace/attention_confirmation
index=$1
case "$index" in 0|1|2|3) ;;*) exit 2;;esac
[[ ! -e "shard$index.json" ]] || exit 0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$PWD/libero_cfg" PYTHONPATH="$PWD:/workspace/attention_native/code:/opt/aktok_recovery_sim/LIBERO"
flock -n "recovery_shard$index.lock" /opt/confirmation-vision/bin/python -u run.py --shard "$index" --shards 4 --port "$((31720+index))" >>"shard$index.log" 2>&1
until [[ -s shard0.json && -s shard1.json && -s shard2.json && -s shard3.json ]];do sleep 3;done
python -c 'import json,pathlib;p=pathlib.Path("complete-recovered.part");p.write_text(json.dumps(dict(primary_starts=160,camera_starts=80,replication_starts=40)));p.replace("complete.json")'
