#!/usr/bin/env bash
set -euo pipefail
root=$1
python_bin=$2
base=$(cd "$(dirname "$0")" && pwd)
for n in 1 2;do
 if [[ $n == 1 ]]; then seed=11;else seed=22;fi
 marker="$root/policy/fold1/native/physical_turn_fixed_${seed}/complete.json"
 until [[ -s "$marker" ]];do sleep 6;done
 "$python_bin" "$base/score.py" "$root" --seeds "$n"
 "$python_bin" "$base/viewer.py" "$root" --seeds "$n"
 "$python_bin" "$base/check_view.py" "$root/seed_panel_${n}/viewer/index.html"
 if [[ $n == 2 ]];then
  "$python_bin" -c 'import json,sys,hashlib;from pathlib import Path;r=Path(sys.argv[1]);s=r/"seed_panel_2/scores.json";x=json.loads(s.read_text());assert x["physical_rollouts"]==x["matched_raw_digests"]==480 and x["cold_models"]==12;z={"complete":True,"physical_rollouts":480,"cold_models":12,"seeds":[11,22],"raw_digest_file":hashlib.sha256((s.parent/"raw_sha256.json").read_bytes()).hexdigest(),"scores":hashlib.sha256(s.read_bytes()).hexdigest(),"prefix_failures":len(x["prefix_failures"])};[(r/(role+"_release.json")).write_text(json.dumps(z,indent=2)+"\n") for role in ("policy",)]' "$root"
 fi
done
