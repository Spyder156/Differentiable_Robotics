#!/usr/bin/env bash
set -euo pipefail
h="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}"
r=/workspace/libero_backend_v1
remote=(bash sim/libero_backend_v1_pi/host.sh)
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
for script in bootstrap.sh prepare.py install_openpi.sh job.sh; do
  sed "s|/workspace/full_pi_pilot|$r|g" "sim/full_pi_pilot/$script" >"$temp/$script"
done
sed "s|/workspace/full_pi_pilot|$r|g" sim/full_pi_pilot/native.py >"$temp/native_env.py"
cp sim/recovery_integration_mechanism/public_runtime.sh sim/sim_client.py sim/sim_server.py "$temp"
echo "7c07382b0879575784a6cc9fe3ae8dd66e1c09aff38a0f82c0106dcb49acadbb  $h/libero_backend_v1/registry/registration.json" | sha256sum -c -
until "${remote[@]}" "mkdir -p $r/{code,registry,source/meta,assets/openpi-cache/big_vision,logs,activity,outputs,native/sanity}"; do sleep 5; done
tar -cf - -C "$temp" . | "${remote[@]}" "tar --no-same-owner -xf - -C $r/code"
tar -cf - -C "$h/libero_backend_v1" registry | "${remote[@]}" "tar --no-same-owner -xf - -C $r && cp $r/registry/episodes.json $r/source/episodes.json"
tar -cf - -C "$h/multichunk/foundation/assets/openpi-cache/big_vision" paligemma_tokenizer.model | "${remote[@]}" "tar --no-same-owner -xf - -C $r/assets/openpi-cache/big_vision"
tar -cf - -C "$h/data/libero_subset/meta" tasks.jsonl info.json episodes.jsonl | "${remote[@]}" "tar --no-same-owner -xf - -C $r/source/meta"
tar -cf - -C "$h/full_pi_pilot/native/sanity" positive.npz | "${remote[@]}" "tar --no-same-owner -xf - -C $r/native/sanity"
"${remote[@]}" "cd $r && { nohup bash code/job.sh fit bash code/bootstrap.sh >logs/setup.log 2>&1 </dev/null & }"
