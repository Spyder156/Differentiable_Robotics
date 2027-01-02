#!/usr/bin/env bash
# Let all in-flight 32 MiB blocks finish before reloading the new priority order.
set -euo pipefail
h="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}/libero_backend_v1/pi"
touch "$h/archive.stop"
while systemctl --user is-active --quiet aktok-libero-pi-weight-archive.service; do sleep 3; done
mv "$h/archive.stop" "$h/weight_priority_reload.done"
systemd-run --user --no-block --unit=aktok-libero-pi-weight-archive --property=Restart=on-failure --property=WorkingDirectory="$PWD" /usr/bin/python3 sim/libero_backend_v1_pi/weights.py
