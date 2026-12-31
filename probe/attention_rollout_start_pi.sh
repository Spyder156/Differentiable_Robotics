#!/usr/bin/env bash
set -euo pipefail
cd /workspace/attention_native
until [[ -e /workspace/mechanism/public.ready && -e /opt/aktok_openpi_recovery/staged ]];do sleep 3;done
source code/attention_rollout_env.sh
exec "$py" -u code/attention_rollout_pi.py --socket "$PWD/pi.sock" --weights /opt/aktok_openpi_recovery/assets/pi05_libero
