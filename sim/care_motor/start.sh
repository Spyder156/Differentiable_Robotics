#!/usr/bin/env bash
set -euo pipefail
host=(bash sim/care_motor/host.sh)
"${host[@]}" 'mkdir -p /workspace/care_motor'
tar -cf - -C sim/care_motor protocol.json residual.py fit.py native.py service.sh | "${host[@]}" 'tar --no-same-owner -xf - -C /workspace/care_motor'
"${host[@]}" 'cd /workspace/care_motor; nohup bash service.sh train >train.log 2>&1 </dev/null & nohup bash service.sh native >native.log 2>&1 </dev/null &'
