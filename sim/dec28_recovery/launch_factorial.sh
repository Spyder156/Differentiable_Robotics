#!/usr/bin/env bash
set -eu
cd /workspace/dec28_recovery
for arm in v1_nomemory v1_memory v2_nomemory;do
  export RECOVERY_TRACK_MEMORY=0 RECOVERY_VISION_SOCKET=/tmp/dec28_recovery_vision.sock
  if test "$arm" = v2_nomemory;then export RECOVERY_VISION_SOCKET=/tmp/dec28_adapt_vision.sock;fi
  if test "$arm" = v1_memory;then export RECOVERY_TRACK_MEMORY=1;fi
  bash code/native_pool.sh validation_factorial/"$arm" relative 36,37 'nominal:none,empty:none,nominal:approached_mug_shift,empty:plate_shift' source 5 --force-only
done
python code/actor_factorial.py .
