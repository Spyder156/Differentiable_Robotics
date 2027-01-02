"""Scope-limited durable mirror with a heartbeat only on real producer changes."""
import sys,time,json,hashlib,subprocess,os
from pathlib import Path
H=Path('/media/raghav/HardDrive1/ActionTokenisation/libero_backend_v1/act')
def atom(p,s):
    p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.partial');t.write_text(json.dumps(s));t.replace(p)
def main():
    last=''
    while not (H/'worker/retired.json').exists():
        try:
            cmd="cd /workspace/standard_act; find logs runs wide followup intermediate_timing warm volume neutral_clock action_credit models profiles return source/parquet data -type f -printf '%p %s %T@\\n' 2>/dev/null | sort | sha256sum"
            digest=subprocess.check_output(['bash','benchmark/act/host.sh',cmd],timeout=26).decode().strip()
            # A remote production pause can be a long, still-progressing HDD mirror. Include only
            # actual producer/transfer outputs, excluding this heartbeat and the generated readers.
            roots=[str(H/x) for x in ('models','runs','wide/runs','followup/seed22/runs','followup/rollin/runs','intermediate_timing/runs','warm/runs','volume','neutral_clock','action_credit') if (H/x).exists()]
            scan=subprocess.run(['find',*roots,'-type','f','-printf','%p %s %T@\n'],capture_output=True,check=True,timeout=30)
            local=hashlib.sha256(scan.stdout).hexdigest()
            combined=(digest,local)
            if last!=combined:last=combined;atom(H/'worker/activity.json',dict(producer_sha=digest,mirror_metadata_sha=local,time=time.time()))
        except Exception as e:print(type(e).__name__,flush=True)
        time.sleep(30)
if __name__=='__main__':main()
