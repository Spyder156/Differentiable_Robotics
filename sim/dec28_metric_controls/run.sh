#!/bin/bash
set -eu
cd /workspace/dec28/clock/metric_controls
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export PYTHONPATH=/workspace/dec28/clock/metric_replication/code:/workspace/dec28/clock/encoder/code:/workspace/aktok/multichunk/foundation/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim:/workspace/sim/LIBERO
if [[ $1 == fit ]];then
 exec python -u control.py fit . /workspace/dec28/options_data /workspace/aktok/text_clip.npz
else
 until test -s fits.complete && test -s "../metric_replication/native_$1.complete";do sleep 15;done
 exec python -u control.py native . /workspace/dec28/options_data /workspace/aktok/multichunk/foundation/code/sim_server.py --shard "$1"
fi
