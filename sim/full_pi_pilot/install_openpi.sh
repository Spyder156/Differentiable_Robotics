#!/usr/bin/env bash
set -euo pipefail
cd /workspace/full_pi_pilot
export GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=hardlink OPENPI_DATA_HOME="$PWD/assets/openpi-cache"
uv venv --allow-existing --python /usr/bin/python3 /opt/full_pi_tools
uv pip install --python /opt/full_pi_tools uv==0.14.0
export PATH="/opt/full_pi_tools/bin:$PATH"
python_request=3.11.18
if ! uv python install "$python_request"; then python_request=3.11; uv python install "$python_request"; fi
export UV_PROJECT_ENVIRONMENT="$PWD/venv"
curl -fLsS --retry 3 https://codeload.github.com/Physical-Intelligence/openpi/tar.gz/215abfb217dbac7d5f1273282331b9b1866c0479 -o /tmp/full_pi_release.tar.gz
mkdir -p release lerobot
tar --strip-components=1 -C release -xzf /tmp/full_pi_release.tar.gz
curl -fLsS --retry 3 https://codeload.github.com/huggingface/lerobot/tar.gz/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5 -o /tmp/full_pi_lerobot.tar.gz
tar --strip-components=1 -C lerobot -xzf /tmp/full_pi_lerobot.tar.gz
( cd release
  uv sync --frozen --no-dev --python "$python_request" --no-install-package gym-aloha --no-install-package mujoco --no-install-package lerobot
  uv pip install --python "$UV_PROJECT_ENVIRONMENT" --no-deps ../lerobot
) >logs/venv.log 2>&1
"$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY' >runtime.json.tmp
import json,sys
import jax,flax,lerobot,optax,orbax.checkpoint
from openpi.training import config
from openpi.models import tokenizer
assert tuple(jax.devices())[0].platform=='gpu'
model=config.get_config("pi05_libero").model
assert model.pi05 and model.action_horizon==10
tokens=tokenizer.PaligemmaTokenizer().tokenize("pick up the mug")
print(json.dumps({'devices':[str(d) for d in jax.devices()],'jax':jax.__version__,'python':sys.version,'architecture':str(model),'tokenized':int(tokens[1].sum())}))
PY
mv runtime.json.tmp runtime.json
