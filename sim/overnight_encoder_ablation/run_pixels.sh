#!/usr/bin/env bash
set -euo pipefail
root=/workspace/encoder_ablation
cd "$root"
export AKTOK_PAIRED_CAMERA="$root" HF_HOME="${AKTOK_CAMERA_HF:-/workspace/aktok/hf}" HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
export MODE=full ANCHOR=ccos W_VAR=1 STILL_NORM=median PACE=pixel STEPS=6000 BS=16 EVAL_EVERY=6000
while [[ ( ! -f assets.ready && ! -f pixel_source.ready ) || ! -f packages.ready ]];do sleep 10;done
python code/pixel_protocol.py "$root"
for arm in ordered static;do
 export AKTOK_CAMERA_ARM="$arm" RUN="paired_camera_$arm"
 if [[ "$arm" == ordered ]];then export WEIGHTS=1,1,1,0.5;else export WEIGHTS=1,0,1,0;fi
 if [[ ! -s "weights/$arm.pt" ]];then
  python -u code/train_encoder.py >"logs/pixel_$arm.log" 2>&1
  mv "/workspace/aktok/$RUN/${RUN}_step6000.pt" "weights/$arm.pt"
 fi
done
cmp ordered_initial.sha256 static_initial.sha256
python -c 'import numpy as np; a=np.load("ordered_shift_scale.npy");assert a.shape==(6000,) and np.isfinite(a).all() and a.min()>0'
for arm in ordered static;do
 if [[ ! -f "$arm/export.json" ]];then
  python -u code/export_features.py "$root" "$arm" >"logs/export_$arm.log" 2>&1
 fi
done
until [[ -f assets.ready ]];do sleep 10;done
for arm in ordered static;do touch "$arm/features.ready";done
date -u >pixel.complete
