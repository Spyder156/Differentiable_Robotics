"""Continue collection and preserve the prospective predictor/outcome release order."""
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
import time
from study import ROOT,HERE,record,digest

def run(script,*args):
    for i in range(6):
        result=subprocess.run([sys.executable,'-u',str(HERE/script),*args])
        if result.returncode==0:return
        time.sleep(min(18*(i+1),90))
    raise RuntimeError(f'{script} {args} failed repeatedly')

if __name__=='__main__':
    run('predict.py','register')
    # The original source service may be running before this durable supervisor was launched.
    while subprocess.run(['systemctl','--user','is-active','--quiet','aktok-care-forks-fit.service']).returncode==0:time.sleep(15)
    for split in ('fit','validation'):
        run('study.py',split)
        run('release.py',split)
    run('predict.py','train')
    run('study.py','test')
    run('predict.py','seal')
    run('release.py','test')
    run('report.py')
    record(ROOT/'complete.json',dict(verification=digest(ROOT/'test/release/verified.json'),predictions=digest(ROOT/'fits/decision_lock.json'),
         summary=digest(ROOT/'summary.json'),finished=datetime.now(timezone.utc).isoformat()),True)
