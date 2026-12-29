#!/usr/bin/env bash
set -eu
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
required=(clock/closure.json joint/closure.json encoder_ablation/closure.json goal_binding/verified.json
          clock_transfer/verified.json camera_chart/static_comparison.json long_geometry/verified.json
          single_cut/verified.json physical_time/fresh_replication/published.json physical_time/direct_fixed/published.json
          dualview/comparison.json encoder_ablation/token_recall/verified_producer.sha256 token_maturity/verified.json
          joint/joint_chart/verified.json encoder_ablation/recovery_credit/verified.json
          encoder_ablation/recovery_replication/verified.json encoder_ablation/path_area/verified.json
          encoder_ablation/fixed_cutter/verified.json encoder_ablation/modality_fork/verified.json
          short_holdout/policy_release.json short_holdout/recovery_release.json)
while true; do
 if [[ -s "$h/camera_chart/verified.json" && -s "$h/encoder_ablation/motor.complete" && ! -s "$h/camera_chart/static_comparison.json" ]]; then
  python sim/overnight_chart/static_comparison.py "$h"
 fi
 if [[ -s "$h/dualview/ordered/verified.json" && -s "$h/dualview/static/verified.json" && ! -s "$h/dualview/comparison.json" ]]; then
  python sim/overnight_dualview/cross_score.py "$h"
 fi
 if [[ -s "$h/token_maturity/verified.json" && ! -s "$h/reader/observed-attention.pdf" ]]; then
  python artifacts/overnight_physics/draw_observed_attention.py "$h"
 fi
 python artifacts/overnight_physics/build_reader.py "$h"
 missing=0
 for result in "${required[@]}"; do
  if [[ ! -s "$h/$result" ]]; then missing=1; fi
 done
 if (( missing == 0 )); then break; fi
 for _ in {1..4}; do sleep 55; done
done
