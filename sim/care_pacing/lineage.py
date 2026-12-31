"""Detect any input or motor divergence before the first changed paid query or rate."""
import json
import numpy as np
from register import ROOT,SEEDS,cases,seal


def arrays(file):
    with np.load(file)as z:
        n=int(z['steps']);start=np.zeros(n,bool);start[z['launch']]=True
        return dict(launch=start,rate=z['advance'],q=z['q'],front=z['front_hash'],wrist=z['wrist_hash'],
                    actions=z['a'],proposal=z['proposal'],goal=int(z['goal']),n=n,fingerprint=str(z['initial']))


def first_false(a,b):
    eq=a==b;eq=eq.all(axis=tuple(range(1,eq.ndim)))if eq.ndim>1 else eq
    indices=np.flatnonzero(~eq)
    return int(indices[0])if len(indices)else None


def pair(a,b):
    n=min(a['n'],b['n']);di=np.flatnonzero((a['launch'][:n]!=b['launch'][:n])|(a['rate'][:n]!=b['rate'][:n]))
    at=int(di[0])if len(di)else n
    differences={k:first_false(a[k][:at+(k!='actions')],b[k][:at+(k!='actions')])for k in ('actions','q','front','wrist')}
    qn=int(a['launch'][:at].sum());assert qn==int(b['launch'][:at].sum())
    differences['proposal_index']=first_false(a['proposal'][:qn],b['proposal'][:qn])
    if a['fingerprint']!=b['fingerprint']:differences['initial']=0
    return dict(first_changed_operation=at if len(di)else None,common_control_prefix=at,
        first_query_delta=bool(len(di)and a['launch'][at]!=b['launch'][at]),first_rate_delta=bool(len(di)and a['rate'][at]!=b['rate'][at]),
        first_unexplained={k:v for k,v in differences.items()if v is not None},outcomes=[a['goal'],b['goal']])


def main():
    refs=['fixed-normal','geom-normal']
    pairs=[('geom-normal','fixed-normal')]
    for seed in SEEDS:
        for m in ('uniform','weighted'):
            f=f'fixed-{m}{seed}';g=f'geom-{m}{seed}'
            pairs.extend([(f,refs[0]),(g,refs[1]),(g,f)])
        pairs.extend([(f'fixed-weighted{seed}',f'fixed-uniform{seed}'),(f'geom-weighted{seed}',f'geom-uniform{seed}')])
    summaries={a+'__'+b:[]for a,b in pairs}
    for c in cases('final'):
        ctx={}
        for a in set(k for pair_ in pairs for k in pair_):
            group='reference'if a in refs else'learned'
            ctx[a]=arrays(ROOT/group/'branches'/(c['id']+'_'+a+'.npz'))
        for a,b in pairs:summaries[a+'__'+b].append(dict(id=c['id'],**pair(ctx[a],ctx[b])))
    output={}
    for name,rows in summaries.items():
        exact=[v for v in rows if not v['first_unexplained']]
        sums=lambda seq:np.asarray([v['outcomes']for v in seq],int).reshape(-1,2).sum(0).tolist()
        output[name]=dict(starts=len(rows),changed_operation=sum(v['first_changed_operation']is not None for v in rows),
                           exact_previous=len(exact),goals_all=sums(rows),goals_exact=sums(exact),rows=rows)
    seal(ROOT/'lineage.json',output)

if __name__=='__main__':main()
