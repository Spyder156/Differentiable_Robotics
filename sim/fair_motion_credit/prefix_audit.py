"""Independently check shared observations, proposal bytes and controls before first clock divergence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from protocol import ROOT,digest,record


def before(a,b):
    n=min(int(a['steps']),int(b['steps']))
    la=a['launch'];lb=b['launch'];moves=sorted(set(la[la<n].tolist())^set(lb[lb<n].tolist()))
    t=moves[0] if moves else n
    qend=min(t+1,len(a['q']),len(b['q']))
    initial=np.asarray(a['start'])==np.asarray(b['start'])
    def differing(x,y):return int(np.any(x.reshape(len(x),-1)!=y.reshape(len(y),-1),axis=-1).sum()) if len(x) else 0
    d=dict(initial=int((~initial).sum()),front=int(np.count_nonzero(a['front_hash'][:qend]!=b['front_hash'][:qend])),
           wrist=int(np.count_nonzero(a['wrist_hash'][:qend]!=b['wrist_hash'][:qend])),
           q=differing(a['q'][:qend],b['q'][:qend]),a=differing(a['a'][:t],b['a'][:t]),
           previous=differing(a['prev'][:qend],b['prev'][:qend]),plans=differing(a['proposal'][la<t],b['proposal'][lb<t]))
    return dict(tick=t,boundary_diverged=bool(moves),exact=not any(d.values()),control_exact=d['a']==0 and d['plans']==0,
                goals=[int(a['success']),int(b['success'])],steps=[int(a['steps']),int(b['steps'])],diffs=d)


def audit(directory):
    shape=json.loads((directory/'roster.json').read_text())
    grouped={r['tag']:{v['case']['id']for v in shape if v['tag']==r['tag']} for r in shape}
    comparisons=[];tagset=set(grouped)
    for t in sorted(tagset-{'fixed10'}):
        refs={'fixed10'}
        if 'turn' in t:refs.add(t.replace('turn','direct'))
        if t.endswith('_donor'):refs.add(t.removesuffix('_donor'))
        if t.startswith('new_return_'):refs.add(t.replace('new_return_','masked_'))
        for other in sorted((refs&tagset)-{t}):comparisons.append((t,other))
    by_pair={};detail={}
    for a,b in comparisons:
        vals=[]
        for id in sorted(grouped[a]&grouped[b]):
            p=directory/a/(id+'.npz');q=directory/b/(id+'.npz')
            if not(p.is_file() and q.is_file()):continue
            with np.load(p) as x,np.load(q) as y:r=before(x,y)
            vals.append(r);detail[a+'/'+b+'/'+id]=r
        if not vals:continue
        ok=[r for r in vals if r['exact']]
        by_pair[a+'/'+b]=dict(n=len(vals),strict=len(ok),exact_prechoice_controls=sum(r['control_exact'] for r in vals),
            clean_prefix_controls=sum(r['tick'] for r in ok),causal_forks=sum(r['boundary_diverged'] for r in vals),
            initial_disagreements=sum(r['diffs']['initial']>0 for r in vals),prior_proposal_disagreements=sum(r['diffs']['plans']>0 for r in vals),
            paired_goals_exact=np.sum([r['goals'] for r in ok],axis=0).tolist() if ok else [],all_goals=np.sum([r['goals'] for r in vals],axis=0).tolist())
    record(directory/'prefix.json',dict(same_motor='A common preboundary command trace is expected for all frozen action producers. The unified shared-camera actor may change proposals before renewal timing differs.',groups=by_pair,records=detail))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',nargs='?',type=Path,default=ROOT/'native');audit(p.parse_args().directory)
