#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export ACQUISITION_ROOT=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
until [[ -f scores.complete ]];do sleep 15;done
python -u code/dense.py >logs/latency.log 2>&1
until [[ -s recovery/outcomes.json && -f initial_audit.complete && -f turns_orthogonal.complete && -s physics_inventory.json && -s tracking/outcomes.json && -f atlas.complete && -f sensory_split.complete && -f binding.complete && -f stratified.complete && -s realized_motion.json && -s visible_changes.json ]];do sleep 15;done
python -u code/recovery_stratified.py >logs/recovery_stratified.log 2>&1
python -u code/recovery_timing_null.py >logs/recovery_timing_null.log 2>&1
python -u code/report.py >logs/report.log 2>&1
python -u code/reader.py "$PWD" >logs/reader.log 2>&1
python -u code/control_reader.py >logs/control_reader.log 2>&1
python -u code/publish.py >logs/publish.log 2>&1
python -u code/archive.py seal "$PWD" >logs/seal.log 2>&1
