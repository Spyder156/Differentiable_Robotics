#!/usr/bin/env bash
set -euo pipefail
f=/workspace/aktok/multichunk/foundation
uv=/tmp/aktok_openpi_tools/bin/uv
export UV_PROJECT_ENVIRONMENT=/tmp/aktok_openpi_venv311 UV_CACHE_DIR=/dev/shm/aktok_openpi_uvcache UV_LINK_MODE=copy
cd "$f/upstream"
test "$(git rev-parse HEAD)" = 215abfb217dbac7d5f1273282331b9b1866c0479
test "$(git -C /tmp/clock_lerobot rev-parse HEAD)" = 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
"$uv" sync --frozen --no-dev --python 3.11.18 --no-install-package gym-aloha --no-install-package mujoco --no-install-package lerobot
"$uv" pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps /tmp/clock_lerobot
git rev-parse HEAD > "$f/runtime.complete"
test -s "$f/assets_verified"
grep -c ': OK' "$f/independent_16_checksums.txt" | grep -x 16
date -u > "$f/staging.complete"
