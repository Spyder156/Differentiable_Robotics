#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
mkdir -p activity logs/bench
exec 6>>activity/benchmark_curriculum.lock
flock -n 6 || exit 0
await_file() {
    until [[ -s "$1" ]]; do
        [[ ! -e stop_new_work ]] || exit 75
        sleep 5
    done
}
await_file runtime.json
await_file source/verified.json
await_file native/sanity/verified.json
until [[ -e public.ready ]]; do [[ ! -e stop_new_work ]] || exit 75; sleep 5; done
for rung in 128 512 2048; do
    if [[ "$rung" != 128 ]]; then
        for mode in stock turn; do
            bash code/bench/fit.sh "$mode" "$rung" >"logs/bench/$mode$rung.log" 2>&1
        done
    fi
    for arm in native_return geometry_return; do
        mode=stock; [[ "$arm" == native_return ]] || mode=turn
        await_file "outputs/$mode/step$(printf '%06d' "$rung")/receipt.json"
        bash code/bench/outcome.sh "$arm" "$rung" >"logs/bench/$arm$rung.log" 2>&1
    done
done
