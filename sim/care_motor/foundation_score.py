"""Independently verify official-policy counterfactual outputs and exact overlap."""
import json,sys
from pathlib import Path
import numpy as np
from score import sha

def main(folder):
    root=folder/'native';rows=[];files={}
    for init in (19,43):
        for suite in ('10','goal','object','spatial'):
            for task in (0,4):
                key=f'{suite}_{task}_{init}';reference=None
                for p in sorted(root.glob(key+'_*')):
                    name=p.stem[len(key)+1:]
                    raw=root/p.read_text() if p.suffix=='.alias' else p
                    with np.load(raw) as z:
                        ticks=np.arange(len(z['actions']))
                        assert np.array_equal(z['starts'],np.arange(0,len(ticks),8)) and np.array_equal(z['actions'],z['plans'][ticks//8,ticks%8])
                        if name=='unchanged':assert np.array_equal(z['base'],z['plans'])
                        fingerprint=tuple(z['initial'])
                        if reference is None:reference=fingerprint
                        assert fingerprint==reference
                        rows.append(dict(method=name,suite=suite,task=task,init=init,success=int(z['success']),steps=len(ticks),physical=raw==p,coef=float(z['coef'])))
                    files[p.name]=sha(p)
    groups={}
    for r in rows:
        d=groups.setdefault(r['method'],[0,0,0,0]);d[2*(r['suite']=='10')]+=r['success'];d[2*(r['suite']=='10')+1]+=1
    assert len(groups)>=7 and all(a[1]==12 and a[3]==4 for a in groups.values())
    data=folder/'scores.json';data.write_text(json.dumps(dict(rows=rows,groups=groups,files=files),indent=2))
    (folder/'verified.json').write_text(json.dumps(dict(rows=len(rows),independent_physical=sum(r['physical'] for r in rows),sha=sha(data)))+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
