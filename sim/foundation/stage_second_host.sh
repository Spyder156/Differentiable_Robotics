#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/foundation
cd "$root"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install --disable-pip-version-check -q --target /tmp/aktok_openpi_tools 'uv==0.14.0' google-crc32c
(
  export PYTHONPATH=/tmp/aktok_openpi_tools
  for attempt in 1 2 3; do
    if python -u code/fetch.py; then break; fi
    sleep 3
  done
  test -s assets/download.complete
  cmp expected_C/gcs_objects.json assets/gcs_objects.json
  cmp expected_C/tokenizer.json assets/tokenizer.json
  cd assets/pi05_libero
  sha256sum --check ../../expected_C/checkpoint.sha256 >../../independent_16_checksums.txt
  date -u >../../assets_verified
) >assets_stage.log 2>&1 &
asset_pid=$!
export GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT=/tmp/aktok_openpi_venv311 UV_CACHE_DIR=/dev/shm/aktok_openpi_uvcache UV_LINK_MODE=copy
if [ ! -d upstream/.git ]; then
  git init -q upstream
  git -C upstream remote add origin https://github.com/Physical-Intelligence/openpi
fi
git -C upstream fetch --depth 1 origin 215abfb217dbac7d5f1273282331b9b1866c0479
git -C upstream checkout --detach --quiet FETCH_HEAD
cd upstream
/tmp/aktok_openpi_tools/bin/uv python install 3.11.18
/tmp/aktok_openpi_tools/bin/uv sync --frozen --no-dev --python 3.11.18 --no-install-package gym-aloha --no-install-package mujoco
git rev-parse HEAD >../runtime.complete
wait "$asset_pid"
date -u >../staging.complete
