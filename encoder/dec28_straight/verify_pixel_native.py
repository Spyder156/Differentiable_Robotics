"""Validate all native ACT placements, exact planning budgets and archive checksums."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def run(folder,checkpoint):
    meta=json.loads((folder/'complete.json').read_text());assert meta['weight']==checkpoint and len(meta['records'])==32
    groups={}
    for path,digest in meta['records'].items():
        file=folder/path;assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
        with np.load(file) as f:
            key=(str(f['suite']),int(f['task']),int(f['init']));arm=str(f['kind'])
            groups.setdefault(key,[]).append([str(f['reset']),str(f['camera']),arm,int(f['success']),int(f['steps'])])
            steps=int(f['steps']);calls=f['calls']
            for start in range(0,(steps//20)*20,20):
                phase=calls[(calls>=start)&(calls<start+20)]-start
                assert len(phase)==2 and phase[0]==0 and 6<=phase[1]<=14
                if arm=='fixed':assert phase[1]==10
    assert len(groups)==16 and all(len(a)==2 and a[0][:2]==a[1][:2] for a in groups.values())
    (folder/'verified.json').write_text(json.dumps(dict(checkpoint=checkpoint,starts=16,paths=32,rows={str(k):v for k,v in groups.items()}),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('checkpoint');a=p.parse_args();run(a.folder,a.checkpoint)

