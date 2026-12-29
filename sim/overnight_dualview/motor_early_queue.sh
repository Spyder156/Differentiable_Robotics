#!/usr/bin/env bash
set -euo pipefail
root=$1;arm=$2;cd "$root"
export PYTHONPATH="$root/code:$root/actor_runtime" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 8>"outputs/$arm/early_fit.mutex";flock -n 8 || exit 0
until [[ -s early/front_digests.json && -e early/front.ready ]];do sleep 5;done
python code/motor_early.py prepare "$root" "$arm"
for seed in 11 22 33;do
 python -u code/motor_fit.py "$root/early" "$arm" repeat "$seed"
 if [[ -e "source/$arm/features.ready" ]];then break;fi
done
until [[ -e "source/$arm/features.ready" ]];do sleep 10;done
python code/motor_early.py adopt "$root" "$arm"
exec bash code/motor_queue.sh "$root" "$arm" fit
