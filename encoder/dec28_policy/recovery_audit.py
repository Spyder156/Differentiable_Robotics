"""Verify random disturbance timing, actions and first post-disturbance replanning opportunity."""
import hashlib
from collections import defaultdict
import numpy as np
from audit import contrast,key,PARTS,SUITES,read_trial,summarize


def specification(case):
    body=('/'.join(map(str,case))+'/breakdown-v1').encode()
    d=hashlib.sha256(body).digest()
    return (24,46,65,87)[d[0]%4],d[1]%2,(-.8,.8)[d[2]%2]


def integrate(root,result,individuals):
    if not (root/'breakdown').exists():return
    groups=defaultdict(list)
    for p in sorted((root/'native/breakdown').glob('*/*.npz')):
        rep,seed,kind,stress=p.parent.name.split('_')
        with np.load(p) as f:
            fid=tuple([str(f['suite']),int(f['task']),int(f['init'])]);on,axis,ctrl=specification(fid)
            row=read_trial(p,override=(on,on+6,axis,ctrl))
            calls=f['calls'];next_calls=calls[calls>on]
            row['reaction_delay']=int(next_calls[0]-on) if len(next_calls) else None
            if len(f['q'])>on+6:row['six_tick_displacement_m']=float(np.linalg.norm((f['q'][on+6]-f['q'][on])[:3]))
        tag='_'.join([rep,kind,stress]);groups[tag].append(row)
        individuals.append(dict(collection='breakdown',tag=tag,**{k:v for k,v in row.items() if k not in ('phase','file')}))
    expected=[(s,t,i,11) for s in SUITES for t in (1,4) for i in (11,36)]
    result['planned']['breakdown']=256;result['counts']['breakdown']=sum(map(len,groups.values()))
    for tag,rows in groups.items():
        values={}
        for g,su in PARTS.items():
            sub=[r for r in rows if r['suite'] in su];val=summarize(sub)
            for k in ('reaction_delay','six_tick_displacement_m'):
                amount=[r[k] for r in sub if r.get(k) is not None];val[k]=float(np.mean(amount)) if amount else None
            values[g]=val
        result['outcomes']['breakdown/'+tag]=values
    for rep in ('dino','straight'):
        pairs=[(f'{rep}_live_{e}',f'{rep}_{c}_{e}') for c in ('fixed','signed','direct') for e in (0,1)]
        pairs.extend((f'{rep}_{c}_1',f'{rep}_{c}_0') for c in ('fixed','signed','direct','live'))
        for a,b in pairs:
            result['contrasts'].append(dict(collection='breakdown',first=a,second=b,results={g:contrast(groups[a],groups[b],expected,g) for g in PARTS}))
