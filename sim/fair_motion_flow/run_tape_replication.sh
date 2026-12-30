#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_tape_replication
base=/workspace/fair_anticipation
cp "$base/anticipation.py" "$base/model.py" .
# The original stress server requires a pulse on every trial. A clean reference shares
# its instrumentation and has no registered displacement.
python -c 'from pathlib import Path; p=Path("/workspace/fair_anticipation/stress_server.py").read_text(); key="if age==22:"; assert p.count(key)==1; Path("stress_server.py").write_text(p.replace(key,"if age==22 and dy is not None:"))' 
export PYTHONPATH="$PWD:$base:/workspace/fair_flow" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/fair_flow/cfg BASE_SIM_SERVER="$base/sim_server.py"
children=()
for i in 0 1 2 3; do
    nice -n 12 python -u replicate_tapes.py "$i" 4 >>"lane_$i.log" 2>&1 &
    children+=("$!")
done
for child in "${children[@]}"; do wait "$child"; done
find native -name '*.npz' -print0 | sort -z | xargs -0 sha256sum >checksums.tmp
sha256sum tape_replication.json >>checksums.tmp
mv checksums.tmp checksums.sha256
touch complete
