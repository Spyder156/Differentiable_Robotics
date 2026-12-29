#!/usr/bin/env bash
# Recreate the released OpenPI inference runtime and verify the public checkpoint.
set -euo pipefail
code=/workspace/mechanism/pi_code
base=/opt/aktok_openpi_recovery
mkdir -p "$base" /workspace/aktok/multichunk
if [[ ! -e /workspace/aktok/multichunk/foundation ]]; then ln -s "$base" /workspace/aktok/multichunk/foundation; fi
export GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=hardlink UV_PROJECT_ENVIRONMENT="$base/venv" UV_CACHE_DIR=/root/.cache/uv
if [[ ! -s "$base/assets_verified" ]]; then
    ( set -e
      uv venv --allow-existing --python /usr/bin/python3 "$base/downloader312"
      uv pip install --python "$base/downloader312" requests google-crc32c
      "$base/downloader312/bin/python" -u "$code/fetch.py"
      cd "$base/assets/pi05_libero"
      sha256sum --check "$code/checkpoint.sha256" > "$base/assets_verified.part"
      grep -c ': OK' "$base/assets_verified.part" | grep -x 16
      mv "$base/assets_verified.part" "$base/assets_verified"
    ) > "$base/download.log" 2>&1 &
    assets_pid=$!
else
    assets_pid=""
fi
uv venv --allow-existing --python /usr/bin/python3 "$base/tools"
uv pip install --python "$base/tools" uv==0.14.0
export PATH="$base/tools/bin:$PATH"
uv python install 3.11.18
if [[ ! -f "$base/release/uv.lock" ]]; then
    mkdir -p "$base/release"
    curl -fLsS --retry 3 https://codeload.github.com/Physical-Intelligence/openpi/tar.gz/215abfb217dbac7d5f1273282331b9b1866c0479 -o "$base/release.tar.gz"
    tar --strip-components=1 -C "$base/release" -xzf "$base/release.tar.gz"
fi
if [[ ! -e "$base/lerobot/pyproject.toml" ]]; then
    mkdir -p "$base/lerobot"
    curl -fLsS --retry 3 https://codeload.github.com/huggingface/lerobot/tar.gz/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5 -o "$base/lerobot.tar.gz"
    tar --strip-components=1 -C "$base/lerobot" -xzf "$base/lerobot.tar.gz"
fi
cd "$base/release"
uv sync --frozen --no-dev --python 3.11.18 --no-install-package gym-aloha --no-install-package mujoco --no-install-package lerobot
uv pip install --python "$base/venv" --no-deps "$base/lerobot"
"$base/venv/bin/python" -c 'from openpi.training import config; assert config.get_config("pi05_libero").model.action_horizon == 10'
if [[ -n "$assets_pid" ]]; then wait "$assets_pid"; fi
touch "$base/staged"
