#!/usr/bin/env bash
set -euo pipefail
root=/workspace/overnight_clock
old=/workspace/dec28/clock
foundation=/workspace/aktok/multichunk/foundation
export PYTHONPATH="$root/code:$old/code:/workspace/aktok/multichunk/code:/workspace/sim"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
export OPENPI_DATA_HOME="$foundation/assets/openpi-cache" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=/workspace/overnight_jax
cd "$root"
case "${1:?stage}" in
 train)
    until [[ -s all_0.complete && -s all_1.complete && -f demo_input/ready ]];do sleep 12;done
    python -u code/train.py "$root" >train.log 2>&1;;
 time_fit)
    until [[ -s fit.lock.json && -s demo_timing.json ]];do sleep 10;done
    python -u code/timebase.py fit "$root" >time_fit.log 2>&1;;
 metric_fit)
    until [[ -s active_eval_0.complete && -s active_eval_1.complete ]];do sleep 12;done
    python -u code/metrics_study.py fit "$root" >metric_train.log 2>&1;;
 active_fit)
    until [[ -s active_0.complete && -s active_1.complete ]];do sleep 12;done
    python -u code/active_fit.py train "$root" >active_train.log 2>&1;;
 evaluate|replicate|credit|active|active_eval|metric_eval|time_eval)
    shard=${2:?shard};shards=${3:-2}
    until [[ -s fit.lock.json ]];do sleep 10;done
    if [[ $1 == replicate ]];then until [[ -s all_rollout_0.complete && -s all_rollout_1.complete ]];do sleep 12;done;fi
    if [[ $1 == credit ]];then until [[ -s replication_0.complete && -s replication_1.complete ]];do sleep 12;done;fi
    if [[ $1 == active ]];then until [[ -s credit_0.complete && -s credit_1.complete ]];do sleep 12;done;fi
    if [[ $1 == active_eval ]];then until [[ -s active_heldout_credit.json ]];do sleep 12;done;fi
    if [[ $1 == metric_eval ]];then until [[ -s metric_fit.complete ]];do sleep 12;done;fi
    if [[ $1 == time_eval ]];then until [[ -s metric_eval_0.complete && -s metric_eval_1.complete && -s time_fit/fit.lock.json ]];do sleep 12;done;fi
    sock=/tmp/overnight_eval_${shard}_$BASHPID.sock
    parity="$root/${1}_official_$shard";mkdir -p "$parity";cp protocol.json "$parity/protocol.json"
    PYTHONPATH="$old/authors/src" /tmp/aktok_openpi_venv311/bin/python -u "$old/code/traced.py" "$parity" "$foundation/assets/pi05_libero" "$sock" >"$parity/log" 2>&1 &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    until [[ -S "$sock" ]];do kill -0 "$pid";sleep 2;done
    if [[ $1 == time_eval ]];then
        python -u code/timebase.py deploy "$root" "$sock" "$shard" "$shards" >"time_eval_$shard.log" 2>&1
    elif [[ $1 == metric_eval ]];then
        python -u code/metrics_study.py deploy "$root" "$sock" "$shard" "$shards" >"metric_eval_$shard.log" 2>&1
    elif [[ $1 == active ]];then
        python -u code/active_sources.py run "$root" "$sock" "$shard" "$shards" >"active_$shard.log" 2>&1
    elif [[ $1 == active_eval ]];then
        python -u code/active_fit.py deploy "$root" "$sock" "$shard" "$shards" >"active_eval_$shard.log" 2>&1
    elif [[ $1 == credit ]];then
        python -u code/credit_probe.py run "$root" "$sock" "$shard" "$shards" >"credit_$shard.log" 2>&1
    elif [[ $1 == replicate ]];then
        python -u code/replication.py run "$root" "$sock" "$shard" "$shards" >"replication_$shard.log" 2>&1
    else
        python -u code/rollout.py "$root" "$sock" all "$shard" "$shards" >"rollout_$shard.log" 2>&1
    fi
    wait "$pid";;
 *) exit 2;;
esac
