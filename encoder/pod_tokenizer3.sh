#!/usr/bin/env bash
# Fair comparison, image-only, same model/decoder for every chunker: turn cuts on smoothed DINO -> fixed matched to their
# median length -> fixed 10 -> turn cuts on the Inertia v1b surface. Then stage 2 (next move) inside each run.
set -uo pipefail
ROOT=${1:-/workspace/aktok}; export AKTOK_ROOT=$ROOT
cd "$(dirname "$0")"
echo "=== turns_dino ==="; CUTS=turns_dino PROM=0.1 W=5 RUN=tok4_turns_dino python tokenizer_train3.py
L=$(python -c "import json; print(max(2, int(round(json.load(open('$ROOT/tokenizer3/tok4_turns_dino/log.json'))['len_median']))))")
echo "=== fixed matched L=$L ==="; CUTS=fixed SEG_LEN=$L RUN=tok4_fixed_len$L python tokenizer_train3.py
echo "=== fixed 10 ==="; CUTS=fixed SEG_LEN=10 RUN=tok4_fixed_len10 python tokenizer_train3.py
echo "=== turns_v1b ==="; CUTS=turns_v1b PROM=0.1 W=3-5-8 RUN=tok4_turns_v1b python tokenizer_train3.py
echo "DONE all tokenizer3 runs"
