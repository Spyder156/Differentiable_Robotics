"""Grade the prescribed diagnostics and archive the self-contained qualitative/quantitative report."""
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile
from study import ROOT,HERE,record,digest
def run(name,*args):subprocess.run([sys.executable,str(HERE/name),*args],check=True)
if __name__=='__main__':
    for s in ('fit','validation','test'):
        while not (ROOT/s/'release/verified.json').is_file():time.sleep(20)
        run('dynamics.py',s)
    while not (ROOT/'complete.json').is_file():time.sleep(15)
    run('paired_geometry.py','score');run('results_page.py')
    for s in ('fit','validation','test'):
        while not (ROOT/'reader'/s/'verified.json').is_file():time.sleep(15)
        run('browser_check.py',s+'.html')
    reader=ROOT/'reader';dest=ROOT/'care-fork-reader.zip';temp=dest.with_suffix('.part');ledger={}
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
        for p in sorted(reader.rglob('*')):
            if not p.is_file() or 'preview' in str(p.relative_to(reader)):continue
            name=str(p.relative_to(reader));ledger[name]=digest(p);z.write(p,name)
        files=[ROOT/'registration.json',ROOT/'roster.json',ROOT/'summary.json',ROOT/'paired_geometry.json',ROOT/'fits/lock.json',ROOT/'fits/decision_lock.json']
        for s in ('fit','validation','test'):
            files.extend(ROOT/s/'release'/k for k in ('cases.json','dynamics.json','verified.json'))
        for p in files:
            n='evidence/'+str(p.relative_to(ROOT));ledger[n]=digest(p);z.write(p,n)
    with zipfile.ZipFile(temp)as z:
        import hashlib
        assert z.testzip()is None and set(z.namelist())==set(ledger)
        for name,sha in ledger.items():assert hashlib.sha256(z.read(name)).hexdigest()==sha
    temp.replace(dest);record(ROOT/'archive_verified.json',dict(zip=digest(dest),bytes=dest.stat().st_size,members=len(ledger),source=digest(ROOT/'complete.json'),reader='results.html',camera='test.html'),True)
