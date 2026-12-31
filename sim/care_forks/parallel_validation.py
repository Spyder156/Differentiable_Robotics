"""Borrow the pacing study's released native slots during its protected source-fitting wait."""
import json
import subprocess
import sys
import time
from study import ROOT,SSH,HERE,digest,record
from datetime import datetime,timezone

if __name__=='__main__':
    release=ROOT.parent/'pacing/constant/collected.json'
    while not release.exists():time.sleep(15)
    script="""python - <<'PYREMOTE'
from pathlib import Path
import json
used={int(p.split(':')[1],16)for f in ('/proc/net/tcp','/proc/net/tcp6')for ln in Path(f).read_text().splitlines()[1:]for p,st in [(ln.split()[1],ln.split()[3])]if st=='0A'}
cs=Path('/sys/fs/cgroup')
if (cs/'memory.max').is_file():
    cap=(cs/'memory.max').read_text().strip();cur=int((cs/'memory.current').read_text());stat=dict(x.split()for x in (cs/'memory.stat').read_text().splitlines())
    usable=int(cap)-cur+int(stat.get('inactive_file',0))if cap!='max'else 30<<30
else:
    old=cs/'memory';stat=dict(x.split()for x in (old/'memory.stat').read_text().splitlines())
    usable=int((old/'memory.limit_in_bytes').read_text())-int((old/'memory.usage_in_bytes').read_text())+int(stat.get('total_inactive_file',0))
print(json.dumps({'ports':[p for p in range(27950,27954)if p in used],'effective_bytes':usable}))
PYREMOTE"""
    while True:
        try:r=json.loads(subprocess.check_output(SSH+[script],text=True,timeout=35))
        except (subprocess.SubprocessError,ValueError):time.sleep(18);continue
        if not r['ports'] and r['effective_bytes']>4.2e9:break
        time.sleep(18)
    record(ROOT/'validation_lane.json',dict(release=digest(release),time=datetime.now(timezone.utc).isoformat(),checked=r,port=27950,width=3),True)
    subprocess.run([sys.executable,'-u',str(HERE/'study.py'),'validation','--port','27950','--width','3'],check=True)
