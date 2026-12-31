#!/usr/bin/env bash
# All paths stay inside this study's dedicated native worker.
set -euo pipefail
cd /workspace/attention_native
wait_for() {
    while [[ ! -f "$1" ]]; do sleep 10; done
}
run() {
    bash code/attention_rollout_batch.sh "$1" "$2" "$3" >"$1.log" 2>&1
    test -f "$1.complete"
}
case "$1" in
  whole) wait_for stock.complete; run whole_11 4 28230; run repeat_22 3 28230; run repeat_33 3 28230 ;;
  curve) wait_for validation.complete; run sentinel_repeat 1 28210; run budget 3 28210 ;;
  policy) wait_for fit.complete; wait_for test.complete; wait_for selector/ready; run live 5 28250; run disturbed 5 28250 ;;
  *) exit 2 ;;
esac
