#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/matched_dual/credit
mode=${1:-fixed}
weight="$mode"
camera_stride=0
case "$mode" in
    fixed) dest=/tmp/aktok_matched_dual_credit ;;
    turn|direct) while ! test -s "$h/blind_forks/acquisition.complete"; do sleep 2; done; h="$h/own/$mode"; dest="/tmp/aktok_matched_dual_credit_$mode" ;;
    extension) camera_stride=16; weight=fixed; h="$h/blind_extension"; dest=/tmp/aktok_matched_dual_credit_extension ;;
    blind) weight=fixed; h="$h/blind_forks"; dest=/tmp/aktok_matched_dual_credit_blind ;;
    *) exit 2 ;;
esac
identity="$HOME/.runpod/ssh/runpodctl-ssh-key"
peer=root@213.173.110.156
shell=(ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=5 -i "$identity" -p 28201)
transfer="ssh -o BatchMode=yes -o ServerAliveInterval=15 -i $identity -p 28201"
"${shell[@]}" "$peer" "mkdir -p $dest"
rsync -rt -e "$transfer" sim/matched_dual_credit/{collect,protocol}.py sim/matched_dual_actor/model.py "$h/protocol.json" "$peer:$dest/"
python - "$h" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);registered=json.loads((p/'protocol.json').read_text())['rows'];b=p/'branches'
done=[r['id'] for r in registered if all((b/(r['id']+'_'+a+'.npz')).is_file() for a in ['now','wait'])]
for r in registered:
    if r['id'] not in done:
        done.extend(r['id']+'@'+a for a in ['now','wait'] if (b/(r['id']+'_'+a+'.npz')).is_file())
(p/'resume.json').write_text(json.dumps(done))
PY
rsync -rt -e "$transfer" "$h/resume.json" "$peer:$dest/"
native=/tmp/aktok_matched_dual_native
command="cd $dest && env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$dest:$native/code:/tmp/aktok_recovery_integration/actor:$native/inputs BASE_SIM_SERVER=$native/inputs/sim_server.py LIBERO_CONFIG_PATH=/workspace/sim/cfg MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u collect.py --camera-stride $camera_stride --port ${CREDIT_SIM_PORT:-27740} --width ${CREDIT_SIM_WIDTH:-4} --skip resume.json --protocol protocol.json --weights $native/models/${weight}_11.pt"
python sim/recovery_integration_native/relay.py "$h" "${shell[@]}" "$peer" "$command"
