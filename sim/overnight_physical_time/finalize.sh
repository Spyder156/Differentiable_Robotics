#!/usr/bin/env bash
set -euo pipefail
r=/workspace/physical_time;cd "$r"
export PYTHONPATH="$r/code:$r/legacy/code:$r/actor:$r/inputs" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p reference/{models,locks,code}
for s in 11 22 33;do for m in fixed direct turn inertial_turn;do
 cp -p "legacy/models/${m}_${s}.pt" reference/models
 cp -p "legacy/locks/${m}_${s}.json" reference/locks
done;done
cp -p legacy/code/*.py reference/code/
cp -p legacy/protocol.json reference/protocol.json
if [[ ! -f native_summary.json ]];then
 until [[ -f native_0.complete && -f native_1.complete ]];do sleep 12;done
 python -u code/score_time.py "$r" --complete
fi
until [[ -f clock_only/native.complete && -f audit.complete && -f rank.complete && -f cadence.complete && -f precision.complete && -f geometry_reader.complete ]];do sleep 12;done
[[ -f clock_only/summary.json ]] || python -u code/score_surgery.py "$r"
[[ -f films.complete ]] || python -u code/reader_data.py films
python -u code/paper_figures.py "$r"
python -u code/assemble_report.py "$r"
python -u code/archive_time.py seal "$r"
