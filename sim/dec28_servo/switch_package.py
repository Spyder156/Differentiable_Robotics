"""Create the source and policy stage receipts for the matched transitions experiment."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,shutil
from protocol import sha,save

def seal(study,code,stage):
    root=study/'switches'
    for name in ('switch_native.py','switch_control.py','switch_protocol.py','switch_fit.py'):
        src=code/name;dst=root/name
        if not dst.exists():shutil.copy2(src,dst)
        elif sha(src)!=sha(dst):raise ValueError('Code differs from sealed acquisition at '+name)
    files=['switch_native.py','switch_control.py','switch_protocol.py','switch_fit.py','protocol.json','prefix_commands.npz']
    dest=root/'source_lock.json'
    if stage=='policy':
        dest=root/'launch.json';files+=['source_lock.json','fit.json','weights.npz']
        fit=json.loads((root/'fit.json').read_text());assert sha(root/'weights.npz')==fit['weights']
    hashes={k:sha(root/k)for k in files};record=dict(stage=stage,files=hashes,parent=sha(study/'launch.json'))
    if dest.exists():
        existing=json.loads(dest.read_text())
        assert all(existing[k]==v for k,v in record.items())
    else:save(dest,{**record,'utc':datetime.now(timezone.utc).isoformat()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['source','policy']);p.add_argument('study',type=Path);p.add_argument('code',type=Path);a=p.parse_args();seal(a.study,a.code,a.stage)
