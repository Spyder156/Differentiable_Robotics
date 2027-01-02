#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
until [[ -s outputs/random/s11/turn.json ]];do [[ ! -e stop_new_work ]] || exit 75; sleep 10;done
exec 7>>activity/new_initial_archive.lock
flock -n 7 || exit 0
export PYTHONPATH="$PWD/code/actor:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cores=$(venv/bin/python -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:2])))')
bash code/job.sh archive taskset -c "$cores" nice -n 15 venv/bin/python code/actor/export_init_cpu.py --root "$PWD" --all
bash code/job.sh archive taskset -c "$cores" nice -n 15 venv/bin/python code/actor/init_corrections.py outputs/initial_ir outputs/random/s11/arrays outputs/initial_ir/all_patches --manifest-name all.json
venv/bin/python -c 'import hashlib,json,pathlib; p=pathlib.Path("outputs/initial_ir"); raw=(p/"all_patches/corrections.json").read_bytes(); rows=json.loads(raw); source=json.loads((p/"all.json").read_bytes()); assert set(rows)==set(source) and all(rows[k]["gpu_sha256"]==v["sha256"] for k,v in source.items()); (p/"verified.json").write_text(json.dumps(dict(leaves=len(rows),bytes=sum(v["total_bytes"] for v in rows.values()),correction_bytes=sum(v["patch_bytes"] for v in rows.values()),manifest_sha=hashlib.sha256(raw).hexdigest()),indent=2))'
