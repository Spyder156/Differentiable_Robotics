#!/usr/bin/env bash
set -eu
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
while true;do
 python artifacts/overnight_physics/build_reader.py "$h"
 if [[ -s "$h/clock/closure.json" && -s "$h/joint/closure.json" && -s "$h/encoder_ablation/closure.json" && -s "$h/goal_binding/verified.json" && -s "$h/clock_transfer/verified.json" && -s "$h/camera_chart/verified.json" && -s "$h/long_geometry/verified.json" && -s "$h/single_cut/verified.json" && -s "$h/physical_time/native_summary.json" ]];then break;fi
 for _ in {1..5};do sleep 55;done
done
