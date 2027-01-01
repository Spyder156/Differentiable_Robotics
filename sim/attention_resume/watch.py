"""Release an idle dedicated worker, allowing registered fits and rollouts to finish."""
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import worker

ROOT=worker.ROOT
now=time.time()
def when():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def close(reason):
    worker.save(ROOT/"shutdown_reason.json",dict(reason=reason,checked=when()))
    subprocess.run([sys.executable,str(Path(__file__).with_name("worker.py")),"retire"],check=True)
def monitor():
    if (ROOT/"retired.json").exists() or not (ROOT/"receipt.json").exists():return
    if all((ROOT/(role+".archived.json")).is_file() for role in ("arrival","confirmation")):
        arrival=json.loads((ROOT/"arrival.archived.json").read_text())
        confirmation=json.loads((ROOT/"confirmation.archived.json").read_text())
        if (arrival.get("worker")==json.loads((ROOT/"receipt.json").read_text())["id"]
                and arrival.get("all_producer_digests_matched") and arrival.get("physical_trajectories")==1770
                and confirmation.get("counts")==dict(primary=160,cameras=80,seeds=40)
                and confirmation.get("actor_and_episode_manifest")):
            close("Both GPU studies verified on HDD; remaining selector grading runs locally");return
    dest=ROOT/"progress_watch.json"
    previous=json.loads(dest.read_text()) if dest.is_file() else {}
    probe=r"""python - <<'PYREMOTE'
import json,os
from pathlib import Path
b=Path('/workspace'); state={}
for folder in b.glob('attention*'):
 if not folder.is_dir():continue
 n=0;newest=0;logs=0
 for root,dirs,files in os.walk(folder):
  dirs[:]=[d for d in dirs if d not in ('jit','calibration','dino','prefix','arrived','__pycache__')]
  for n0 in files:
   if not n0.endswith(('.npz','.json','.pt','.log','.alias')):continue
   try:s=os.stat(os.path.join(root,n0))
   except FileNotFoundError:continue
   n+=1; newest=max(newest,int(s.st_mtime));logs+=s.st_size if n0.endswith('.log') else 0
 state[folder.name]=[n,newest,logs]
jobs=[];work_ticks={}
for f in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  a=f.read_bytes().split(b'\0')
  if len(a)>1 and b'python' in os.path.basename(a[0]) and any(v.endswith(b'.py') for v in a[1:]):
   names=[os.path.basename(v).decode(errors='replace') for v in a[1:] if v.endswith(b'.py')]
   jobs.extend(names)
   if set(names).intersection(('train.py','cameras.py','run.py','native.py','parity.py')):
    stat=(f.parent/'stat').read_text().rsplit(')',1)[1].split()
    work_ticks[f.parent.name+'/'+stat[19]]=int(stat[11])+int(stat[12])
 except (FileNotFoundError,PermissionError):pass
print(json.dumps(dict(state=state,jobs=sorted(set(jobs)),work_ticks=work_ticks,ticks_per_second=os.sysconf('SC_CLK_TCK'))))
PYREMOTE"""
    try:
        ret=subprocess.run(["bash","sim/attention_resume/host.sh",probe],text=True,capture_output=True,timeout=40,check=True)
        report=json.loads(ret.stdout.strip())
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        report=dict(state=None,jobs=[],connection=type(error).__name__)
    previous_ticks=previous.get("work_ticks",{})
    productive_cpu=sum(max(0,value-previous_ticks[pid]) for pid,value in report.get("work_ticks",{}).items() if pid in previous_ticks)
    changed=(report["state"] is not None and previous.get("state")!=report["state"]) or productive_cpu>2*report.get("ticks_per_second",100)
    since=now if changed else previous.get("last_progress",now)
    # Initial bootstrap needs a grace period even before a first reachable SSH address.
    if not previous:since=now
    report.update(last_progress=since,utc=when(),idle_seconds=round(now-since))
    worker.save(dest,report)
    if now-since<30*60:return
    active=[name for name in report["jobs"] if name not in ("attention_rollout_pi.py","sim_checked.py","sim_server.py")]
    if active:
        # Long training steps are allowed to finish even if the log is sparse.
        p=subprocess.run(["bash","sim/attention_resume/host.sh","nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits"],capture_output=True,text=True,timeout=30)
        if p.returncode==0 and any(int(x)>0 for x in p.stdout.split() if x.isdigit()):return
        if now-since<60*60:return
    if report["state"] is None:
        # Provider telemetry stays available when the SSH endpoint moves.
        pod=worker.lookup(json.loads((ROOT/"receipt.json").read_text())["id"])
        if pod is None:
            close("Provider already removed the receipted worker");return
        runtime=(pod or {}).get("runtime") or {}
        if not runtime and not (ROOT/"address").exists():
            close("Provider never started the worker or exposed a port");return
        if any((gpu.get("gpuUtilPercent") or 0)>0 for gpu in runtime.get("gpus",[])):
            report.update(last_progress=now,idle_seconds=0,provider_compute_active=True)
            worker.save(dest,report)
            return
        if runtime and now-since<60*60:return
    # Give mirror processes one more cycle. Only dedicated study results are copied.
    safe=subprocess.run(["bash","sim/attention_resume/salvage.sh"],timeout=360,check=False)
    if safe.returncode!=0 and (report["state"] is None or now-since<90*60):return
    close("No advancing study artifacts or productive job observed; final archive attempted")
if __name__=="__main__":monitor()
