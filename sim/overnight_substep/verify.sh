#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
dir="$root/encoder_ablation/substep"
until [[ -s "$dir/scores.json" && -s "$dir/plot_case.npz" ]];do sleep 25;done
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
bash artifacts/dec28/remote.sh vision 'cd /workspace/encoder_ablation/substep && find source capture features -type f -name "*.npz" -print0 | sort -z | xargs -0 sha256sum && sha256sum protocol.json capture.py encode.py score.py scores.json plot_case.npz' >"$dir/producer.sha256"
(cd "$dir" && sha256sum --quiet -c producer.sha256)
(( $(wc -l <"$dir/producer.sha256") == 86 ))
python artifacts/overnight_physics/draw_substeps.py "$root"
sha256sum "$root/reader/solver-geometry.png" "$root/reader/solver-geometry.pdf" >"$dir/figure.sha256"
