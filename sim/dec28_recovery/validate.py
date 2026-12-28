"""Select learned recovery actor by measured native placements on validation only."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
def stats(folder):
    groups={};states=[];records=[]
    for p in sorted(folder.glob('*.json')):
        r=json.loads(p.read_text());states.append(r['digest'])
        for b in r['branches']:
            g=b['chosen']
            if g<0:continue
            kind=r['condition']+'_'+r['disturbance'];v=int(b['success'][g])
            row=dict(group=r['group'],rep=r['rep'],target=g,condition=kind,success=v,initial=r['initial'])
            records.append(row);groups.setdefault(kind,[]).append(v)
    return dict(physical_histories=len(states),n=len(records),success=sum(r['success']for r in records),
                conditions={k:[sum(v),len(v)] for k,v in groups.items()},digests=states,rows=records)
def main(root):
    data={m:stats(root/'validation'/m)for m in ['affine','neural','direct','stale']}
    assert all(v['physical_histories']==32 and v['n']==64 for v in data.values())
    if len({tuple(v['digests'])for v in data.values()})!=1:raise ValueError('Physical starts differ across actor candidates')
    chosen=max(['affine','neural','direct'],key=lambda m:data[m]['success'])
    fi={'affine':root/'source/affine.npz','neural':root/'source/neural.npz','direct':root/'direct.npz'}[chosen]
    out=dict(chosen=chosen,selection='Highest forced-recovery placement success on 64 validation requests; ties use affine, neural, direct order.',
            actor_sha=sha256(fi.read_bytes()).hexdigest(),locator_sha=sha256((root/'locator.pt').read_bytes()).hexdigest(),results=data)
    (root/'actor_lock.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
