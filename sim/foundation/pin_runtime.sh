#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/foundation
canonical=/tmp/aktok_openpi_venv311
exact=/tmp/aktok_openpi_exact311
version="$("$canonical/bin/python" -c 'import sys;print(".".join(map(str,sys.version_info[:3])))')"
if [ "$version" != 3.11.18 ]; then
  uv=/tmp/aktok_openpi_tools/bin/uv
  "$uv" python install 3.11.18
  export GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT="$exact" UV_CACHE_DIR=/dev/shm/aktok_openpi_uvcache UV_LINK_MODE=copy
  cd "$root/upstream"
  "$uv" sync --frozen --no-dev --python 3.11.18 --no-install-package gym-aloha --no-install-package mujoco
  "$exact/bin/python" -c 'import sys;assert sys.version_info[:3]==(3,11,18); from openpi.policies import policy_config'
  # The independent system-Python build is retained intact. Parent jobs use the same
  # canonical path as C, while editable script entry points retain their original path.
  mv "$canonical" "$canonical.system_python_$version"
  ln -s "$exact" "$canonical"
fi
"$canonical/bin/python" -c 'import sys,jax,torch; from openpi.training import config; assert sys.version_info[:3]==(3,11,18); print(sys.version,jax.__version__,torch.__version__,config.get_config("pi05_libero").model.action_horizon)' > "$root/interpreter_check.txt"
