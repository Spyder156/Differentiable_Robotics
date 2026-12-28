"""Read independent native trajectories and verify all registered comparisons."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from plan_register import ARMS,SEEDS,sha,save

def names():
    for s in SEEDS:
        yield "reference",s,"fixed6"
        for a in ARMS:
            for m in ("learned","duration","fixed6"):yield a,s,m
            if a=="visible_signed":yield a,s,"no_alignment"

def measure(x):
    cuts=x['launch'].astype(int);controls=x['a'];n=len(controls);p=x['proposal']
    j=np.searchsorted(cuts,np.arange(n),side='right')-1
    assert np.array_equal(controls,p[j,np.arange(n)-cuts[j]])
    assert n==int(x['steps']) and bool(x['success'])==bool(x['clauses'][-1].all())
    spans=[]
    for t in range(0,n-11,12):
        k=cuts[(cuts>=t)&(cuts<t+12)]
        assert len(k)==2 and k[0]==t and int(k[1]-t) in (2,4,6,8,10)
        spans.append(int(k[1]-t))
    target=x['terminals'].astype(int);eligible=bool(len(target))
    got=bool(x['grasp'][:,target].any()) if eligible else False
    lifted=bool((x['grasp'][:,target]&(x['rise'][:,target]>=.025)).any()) if eligible else False
    event=np.flatnonzero((x['grasp'][:,target]&(x['rise'][:,target]>=.025)).any(1)) if eligible else []
    return dict(success=int(x['success']),steps=n,calls=len(cuts),complete_blocks=len(spans),
                spans=np.bincount(spans,minlength=11)[[2,4,6,8,10]].tolist(),eligible=eligible,grasp=got,lift=lifted,
                first_lift=int(event[0]) if len(event) else None,truth_final=float(x['clauses'][-1].mean()),
                start=x['start'].tolist(),goal=str(x['task_name']),checks=len(x['check_ticks']))

def contrast(a,b,allowed):
    ka={k for k in a if allowed(k[1])};kb={k for k in b if allowed(k[1])};assert ka==kb
    vals=defaultdict(list);wins=losses=hits_a=hits_b=0
    for k in sorted(ka):
        x,y=a[k],b[k];assert x['start']==y['start'];v=x['success']-y['success']
        vals[(k[1],k[2])].append(v);wins+=v==1;losses+=v==-1;hits_a+=x['success'];hits_b+=y['success']
    task=np.asarray([np.mean(v) for v in vals.values()])
    rng=np.random.default_rng(281409);ci=np.quantile(rng.choice(task,(5000,len(task)),replace=True).mean(1),[.025,.975])
    return dict(paired=len(ka),task_count=len(vals),a=hits_a,b=hits_b,wins=wins,losses=losses,delta=float(task.mean()),lo=float(ci[0]),hi=float(ci[1]))

def finish(root):
    root=Path(root);spec=json.loads((root/'protocol.json').read_text());matrix=defaultdict(dict);fingerprints={};weights={};provenance={}
    for seed in SEEDS:
        batches=set()
        for arm in ARMS:
            lock=root/'locks'/f'{arm}_{seed}.json';receipt=json.loads(lock.read_text());p=root/'models'/f'{arm}_{seed}.pt'
            assert receipt['weight']==sha(p) and receipt['protocol']==sha(root/'protocol.json')
            batches.add(receipt['batch_schedule']);weights[p.name]=receipt['weight']
        assert len(batches)==1
    for arm,seed,mode in names():
        tag=f'{arm}_{seed}_{mode}';folder=root/'native'/tag;n=0
        for case in spec['cases']:
            k=(seed,case['suite'],case['task'],case['init'])
            filename=f"{case['suite']}_t{case['task']:02}_i{case['init']:02}.npz";p=folder/filename
            with np.load(p,allow_pickle=False) as data:
                assert str(data['actor'])==tag
                s=measure(data);s.update(case)
            assert fingerprints.setdefault(k[1:],s['start'])==s['start']
            matrix[arm+'_'+mode][k]=s;n+=1
            provenance[str(p.relative_to(root))]=sha(p)
        assert n==len(list(folder.glob('*.npz')))
    summary={};blocks={}
    for label,data in matrix.items():
        summary[label]={}
        for part,allowed in [('all',lambda x:True),('familiar',lambda x:x!='10'),('unseen',lambda x:x=='10')]:
            seq=[v for k,v in data.items() if allowed(k[1])]
            summary[label][part]={k:sum(int(x[k]) for x in seq) for k in ('success','calls','steps','eligible','grasp','lift','complete_blocks')}
            summary[label][part]['n']=len(seq);summary[label][part]['spans']=np.asarray([v['spans'] for v in seq]).sum(0).tolist()
        blocks[label]=[{**r,'seed':key[0]} for key,r in sorted(data.items())]
    pairs=[('visible_turn_learned','blind_turn_learned'),('visible_direct_learned','blind_direct_learned'),
           ('visible_signed_learned','visible_turn_learned'),('visible_signed_learned','visible_direct_learned'),
           ('visible_signed_learned','visible_signed_no_alignment'),('visible_turn_learned','visible_direct_learned')]
    for arm in ARMS:
        pairs.extend([(arm+'_learned',arm+'_duration'),(arm+'_learned',arm+'_fixed6'),(arm+'_learned','reference_fixed6')])
    results={a+' vs '+b:{part:contrast(matrix[a],matrix[b],fn) for part,fn in [('all',lambda x:True),('familiar',lambda x:x!='10'),('unseen',lambda x:x=='10')]} for a,b in pairs}
    save(root/'case_matrix.json',blocks)
    save(root/'summary.json',dict(outcomes=summary,paired=results,native_trajectories=len(provenance),distinct_starts=len(fingerprints),common_fingerprints=True))
    save(root/'native_digests.json',provenance)
    save(root/'verified.json',dict(protocol=sha(root/'protocol.json'),code=spec['code'],frozen=weights,
                                   matrix=sha(root/'case_matrix.json'),summary=sha(root/'summary.json'),native_manifest=sha(root/'native_digests.json'),
                                   total_native=len(provenance),source_dependencies=spec['shared'],all_native_goals_and_schedules_verified=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);finish(p.parse_args().root)

