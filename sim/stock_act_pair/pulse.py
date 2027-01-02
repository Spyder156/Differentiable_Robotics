"""Report actual producer progress separately from large checkpoint transfers."""
from pathlib import Path
import subprocess,time,hashlib,json
R=Path('/media/raghav/HardDrive1/ActionTokenisation/stock_act_pair/worker')
last=None
cmd="cd /workspace/stock_act_pair && find logs models native -type f -not -name '*.part' -printf '%p %s %T@\\n' 2>/dev/null | sort | sha256sum"
while not (R/'retired.json').exists():
    try:
        out=subprocess.check_output(['bash','sim/stock_act_pair/host.sh',cmd],timeout=23).decode().split()[0]
        if out!=last:
            last=out;p=R/'activity.pulse';p.write_text(json.dumps(dict(sha256=out,time=time.time(),source='remote producer file state')));p.replace(R/'activity.json')
    except Exception as e:print(str(e)[:200],flush=True)
    time.sleep(30)
