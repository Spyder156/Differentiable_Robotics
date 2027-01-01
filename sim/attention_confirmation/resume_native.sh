#!/usr/bin/env bash
set -euo pipefail
R=/workspace/attention_confirmation
cd "$R"
workers="${CONFIRMATION_WORKERS:-4}"
until [[ -f camera_fits_complete.json && -e camera_env.ready && -e /workspace/mechanism/public.ready && -S /workspace/attention_native/pi.sock && -f "$R/sim_server.py" ]];do sleep 3;done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH="$R:/workspace/attention_native/code:/opt/aktok_recovery_sim/LIBERO"
export LIBERO_CONFIG_PATH="$R/libero_cfg"
mkdir -p "$LIBERO_CONFIG_PATH";lib=/opt/aktok_recovery_sim/LIBERO/libero/libero
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $lib
bddl_files: $lib/bddl_files
init_states: $lib/init_files
assets: $lib/assets
datasets: /opt/aktok_recovery_sim/LIBERO
EOF
sha256sum --quiet -c native_inputs.sha256
/opt/confirmation-vision/bin/python -u parity.py >parity.log 2>&1
pids=()
for ((i=0;i<workers;i++));do
  (
    for attempt in 1 2 3 4 5;do
        [[ ! -e "shard$i.json" ]] || exit 0
        /opt/confirmation-vision/bin/python -u run.py --shard "$i" --shards "$workers" --port "$((31720+i))" >>"shard$i.log" 2>&1 && exit 0
        sleep 4
    done
    exit 1
  ) &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
python -c 'import json,pathlib;p=pathlib.Path("complete.part");p.write_text(json.dumps(dict(primary_starts=160,camera_starts=80,replication_starts=40)));p.replace("complete.json")'
