"""Build strictly pre-decision inputs; native futures supervise ordered actions and payoff."""
import argparse
import json
from pathlib import Path
import numpy as np
from camera import Camera
from path_model import TICKS, sha
from natural import case_name
from forks import emit

def register(old,root):
    p=json.loads((old/'protocol.json').read_text())
    extra=[dict(suite=s,task=t,init=i) for i in (24,34) for s in ('object','spatial') for t in range(4)]
    roster=[dict(suite=s,task=t,init=i) for i in (8,32,47) for s in ('object','spatial') for t in range(6,10)]
    (root/'protocol.json').write_text(json.dumps({**p,'forks':{'train':extra}},indent=2))
    targets=['fixed6','geo','direct','geometry']
    registered=dict(roster=roster,variants=targets,changes=['none','shift'],source_quarter=['object_0','spatial_1'],
        seeds=[11,22,33],old_source=sha(old/'protocol.json'),new_source=extra,
        primary='equal-weight whole-task success for geometry minus direct on all 48 matched trials; paired task cluster intervals',
        same_budget='all schedules two queries per complete block of 12 controls, additional columns report calls and controls to termination')
    (root/'live_protocol.json').write_text(json.dumps(registered,indent=2))

def pack(root,original):
    camera=Camera()
    out=[]
    for folder in (original,root):
        p=json.loads((folder/'protocol.json').read_text())
        for split,cases in p['forks'].items():
            for case in cases:
                key=case_name(case)
                with np.load(folder/'prefixes'/(key+'.npz')) as prefix:
                    for shock in range(2):
                        base=folder/('branches_'+split)
                        rows=[]
                        for cut in ('late','early'):
                            with np.load(base/(key+f'_s{shock}_{cut}.npz')) as f:
                                rows.append({k:f[k] for k in ('post','action','decision_rgb','decision_q','eligible','success')})
                        a,b=rows
                        if not all(np.array_equal(a[k],b[k]) for k in ('post','decision_rgb','decision_q','eligible')):
                            raise ValueError(('Unmatched physical decision',key,shock))
                        rgb=np.concatenate([prefix['rgb'][-8:-1],a['decision_rgb'][None,::2,::2]])
                        q=np.concatenate([prefix['state'][-8:-1],a['decision_q'][None]])
                        x,c=camera.prefix(rgb,q,prefix['action'][-(len(q)-1):],prefix['plan'][-1],str(prefix['name']))
                        future=np.zeros((2,TICKS,7),dtype='f');mask=np.zeros((2,TICKS),bool)
                        for i,row in enumerate(rows):
                            n=min(TICKS,len(row['action']))
                            if n:
                                future[i,:n]=row['action'][:n];mask[i,:n]=True
                        out.append(dict(split=split,key=key+f'_s{shock}',task=case['suite']+'_'+str(case['task']),
                            eligible=bool(a['eligible']),x=x,context=c,future=future,valid=mask,
                            success=np.array([a['success'],b['success']],dtype=np.int8)))
    if len(out)!=len({r['key'] for r in out}):raise ValueError('Overlapping source/validation/test cases')
    z={k:np.stack([r[k] for r in out]) for k in out[0]}
    emit(root/'inputs.npz',**z)
    print({s:int((z['split']==s).sum()) for s in np.unique(z['split'])},flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','pack']);ap.add_argument('original',type=Path);ap.add_argument('root',type=Path)
    args=ap.parse_args()
    if args.mode=='register':register(args.original,args.root)
    else:pack(args.root,args.original)
