#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=dec29
root=/media/raghav/HardDrive1/ActionTokenisation
role=$1
case "$role" in
  vision) name=dec29_path_demo; src=$name; need='test -s native_results.json && test -s conditioned_native_results.json && test -s coverage_native_results.json';;
  clock) name=dec29_path_clock; src=dec29_clock; need='test -s study.complete';;
  recovery) name=dec29_joint_pixels; src=$name; need='test -s study.complete';;
  *) exit 2;;
esac
receipt="$root/dec29_workers/$role"
exec 9>"$receipt/mirror.lock"
flock -n 9 || exit 2
while :;do
    if ! bash artifacts/dec29/mirror.sh "$role";then sleep 20;continue;fi
    if bash artifacts/dec28/remote.sh "$role" "cd /workspace/$src && $need";then
        bash artifacts/dec29/mirror.sh "$role"
        if bash artifacts/dec28/remote.sh "$role" "python - /workspace/$src $role" <artifacts/dec29/verify_archive.py >"$receipt/digests.part" &&
            python artifacts/dec29/verify_archive.py "$root/$name" "$role" --check "$receipt/digests.part";then
            mv "$receipt/digests.part" "$receipt/digests.txt";date -u >"$receipt/archive.verified"
            break
        fi
    fi
    sleep 100
done
