"""Archive this study's temporary jobs on the existing user pod without touching its lifecycle."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import time

HDD=Path('/media/raghav/HardDrive1/ActionTokenisation/dec28_segmental')
HOST='root@213.173.110.156'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p','28201']
REMOTE='/tmp/aktok28-segmental'
# Restrict process matches to this study's unique working directory and exact executable arguments.
STOP=r"""
from pathlib import Path
import os,signal
root=Path('/tmp/aktok28-segmental')
names={'code/train.py','code/native.py','code/metric_train.py','code/metric_native.py','code/metric_run.sh','code/execution_risk.py','code/execution_native.py','code/execution_run.sh','code/replay_units.py'}
for f in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if Path(os.path.realpath(f.parent/'cwd'))!=root:continue
  args=f.read_bytes().decode(errors='replace').split('\0')
  own=any(a in names for a in args) or (str(root/'code/sim_server.py') in args and any(a in {'21844','21854','21855','21874','21875'} for a in args))
  if own:os.kill(int(f.parent.name),signal.SIGTERM)
 except (FileNotFoundError,ProcessLookupError):pass
(root/'results/deadline_snapshot').write_text('Overnight window closed\n')
"""


def main(when):
    due=datetime.fromisoformat(when).timestamp()
    while time.time()<due:
        remaining=due-time.time()
        time.sleep(min(45,max(0,remaining)))
    done=all((HDD/'results'/p).is_file() for p in ['native.complete','metric/raw.complete','metric/inertia.complete','execution/direct.complete','execution/signed.complete','deployed_replay/complete'])
    if not done:subprocess.run(SSH+[HOST,'python -'],input=STOP,text=True,check=True)
    rsync=['rsync','-rtq','--timeout=150','--exclude=*.part','-e',' '.join(SSH),HOST+':'+REMOTE+'/results/',str(HDD/'results')+'/']
    subprocess.run(rsync,check=True)
    (HDD/'window_closed').write_text(datetime.now(timezone.utc).isoformat()+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--at',required=True);main(p.parse_args().at)
