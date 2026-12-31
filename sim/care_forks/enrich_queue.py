"""Only use the released baseline slots and only after the two fresh predictor seals are open."""
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path
from study import ROOT,HERE,record,digest

if __name__=='__main__':
    while not (ROOT/'complete.json').exists():time.sleep(30)
    subprocess.run([sys.executable,str(HERE/'enrich.py'),'enroll'],check=True)
    for retry in range(5):
        proc=subprocess.run([sys.executable,'-u',str(HERE/'enrich.py'),'collect'])
        if not proc.returncode:break
        time.sleep(18)
    else:raise RuntimeError('enrichment transport failed five times')
    subprocess.run([sys.executable,'-u',str(HERE/'enrich_verify.py')],check=True)
    out=ROOT/'jaw_factorial'
    record(out/'complete.json',dict(summary=digest(out/'summary.json'),cases=digest(out/'verified_cases.json'),
            closure=dt.datetime.now(dt.timezone.utc).isoformat()),True)
