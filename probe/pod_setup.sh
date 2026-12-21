#!/usr/bin/env bash
# One-shot setup + run of the Stage 0a probe on a fresh RunPod pod (image runpod/pytorch 2.8 cu12.8).
# Usage on the pod:  bash pod_setup.sh [/workspace/aktok]
# Expects the probe/ directory (flow.py, select_and_download.py, extract_features.py, analyze.py) to have been
# copied next to this script. Data and features go under $ROOT (a network volume if mounted at /workspace).
set -euo pipefail
ROOT=${1:-/workspace/aktok}
mkdir -p "$ROOT/data/libero_subset" "$ROOT/results"
cd "$(dirname "$0")"

python -m pip install -q --break-system-packages "huggingface_hub>=0.34" pyarrow pandas scikit-learn matplotlib pillow "transformers>=4.50" 2>&1 | tail -1

# point the scripts at the pod's paths (they default to Raghav's HDD)
sed -i "s|/media/raghav/HardDrive1/ActionTokenisation/data/libero_subset|$ROOT/data/libero_subset|g" select_and_download.py extract_features.py analyze.py
sed -i "s|/home/raghav/workspace/research-vault-projects/Action-Tokenisation/probe/results|$ROOT/results|g" analyze.py
export HF_HOME="$ROOT/hf"

python flow.py                      # known-answer tests, must print ALL PASS
python select_and_download.py       # 100 episodes, ~1.7 GB from HF
python extract_features.py          # DINOv2-B features, ~2 min on a 4090
python analyze.py                   # writes $ROOT/results/{probe_results.json,summary.png,episodes.png,RESULTS.md}
echo "probe done -> $ROOT/results"
