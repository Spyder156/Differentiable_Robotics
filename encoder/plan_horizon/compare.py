"""Verify original commands and summarize fully paired plan-only runs on each completed wave."""
import argparse
import json
from pathlib import Path
import numpy as np


def audit(study,name,ref):
    root=study/name
    if not (root/'protocol.json').is_file():return
    spec=json.loads((root/'protocol.json').read_text());rows=[]
    for start in sorted({v['init'] for v in spec['native_panel']}):
        wave=[v for v in spec['native_panel'] if v['init']==start];found=[]
        for case in wave:
            stem=f't{case["task"]:02d}_i{start:02d}_'
            paths={m:root/'native'/(stem+m+'.npz') for m in spec['modes']}
            if not all(p.is_file() for p in paths.values()):break
            old=study/ref/'native'/(stem+'fixed8.npz')
            if not old.exists():break
            with np.load(old) as a,np.load(paths['fixed8']) as b:
                matches={k:bool(np.array_equal(a[k],b[k])) for k in ('sim_digest','camera_digest','action','q','cuts','plans','rgb','wrist','success')}
            arms={};sig=[]
            for m,p in paths.items():
                with np.load(p) as z:
                    cmd=z['action'];cuts=z['cuts'];plans=z['plans'];n=len(cmd);t=np.arange(n);s=np.searchsorted(cuts,t,'right')-1
                    if np.max(t-cuts[s])>=10 or not np.array_equal(cmd,plans[s,t-cuts[s]]):raise ValueError('Applied commands differ from actual motor query')
                    for block in range(n//16):
                        c=cuts[(cuts>=16*block)&(cuts<16*block+16)]-16*block
                        if len(c)!=2 or c[0]!=0 or not 6<=c[1]<=10:raise ValueError('Budget mismatch')
                    sig.append((str(z['sim_digest']),str(z['camera_digest'])))
                    arms[m]=dict(success=int(z['success']),steps=n,calls=len(cuts))
            if len(set(sig))!=1:raise ValueError('Unequal starts within the plan-only cohort')
            for m in ('geometry','free'):
                with np.load(study/ref/'native'/(stem+m+'.npz')) as z:
                    arms[m]=dict(success=int(z['success']),steps=int(z['steps']),calls=len(z['cuts']))
            found.append(dict(**case,arms=arms,parity=matches))
        if len(found)==len(wave):rows.extend(found)
    if not rows:return
    doc=dict(n=len(rows),all_fixed8_parity=all(all(v['parity'].values()) for v in rows),rows=rows)
    doc['arms']={m:{k:sum(r['arms'][m][k] for r in rows) for k in ('success','steps','calls')} for m in rows[0]['arms']}
    path=root/'comparison.json';temp=path.with_suffix('.part');temp.write_text(json.dumps(doc,indent=2));temp.replace(path)
    print(name,doc['n'],doc['all_fixed8_parity'],doc['arms'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args()
    for name,ref in [('plan_native_long','foundation_clock'),('plan_native_new','unseen_instructions')]:audit(a.study,name,ref)
