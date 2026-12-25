"""Pack the five original π0.5 split costs in the exact order of the foundation scale protocol."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(scale,out,design):
    out.mkdir(exist_ok=True,parents=True);protocol=scale/'protocol.json';rows=json.loads(protocol.read_text())['windows']
    names=[r['name'] for r in rows]
    if len(rows)!=2174 or len(set(names))!=len(rows):raise ValueError('Unexpected FoundationScale protocol')
    costs=[]
    for n in names:
        with np.load(scale/'costs'/(n+'.npz'),allow_pickle=False) as f:values=f['cost']
        if values.shape!=(5,) or not np.isfinite(values).all():raise ValueError(n)
        costs.append(values)
    path=out/'costs.npz';tmp=out/'costs.part'
    with tmp.open('wb') as stream:np.savez(stream,cost=np.stack(costs),name=names)
    if path.exists() and sha(path)!=sha(tmp):
        raise ValueError('Existing cost table differs; use a separate study directory')
    tmp.replace(path)
    target=out/'protocol.json'
    if target.exists() and sha(target)!=sha(protocol):raise ValueError('Protocol differs from existing study')
    if not target.exists():shutil.copyfile(protocol,target)
    record=dict(protocol_sha256=sha(protocol),design_sha256=sha(design),cost_sha256=sha(path));dest=out/'source.json'
    if dest.exists():
        if json.loads(dest.read_text())!=record:raise ValueError('Existing fingerprint differs')
        return
    dest.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('foundation_scale',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--design',type=Path,default=Path(__file__).with_name('DESIGN.md'));a=p.parse_args();pack(a.foundation_scale,a.out,a.design)
