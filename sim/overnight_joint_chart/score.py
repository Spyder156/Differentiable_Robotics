"""Pair charted motors with their same-start, frozen-representation ACT references."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(p):return json.loads(p.read_text())


def save(p,data):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(p)


def episode(path,case,weight,lock):
    with np.load(path) as f:
        assert str(f['checkpoint'])==weight and str(f['lock'])==lock
        assert all(str(f[k])==str(case[k]) for k in ('suite','task','init'))
        cut=f['launch'];n=len(f['a']);t=np.arange(n);j=np.searchsorted(cut,t,side='right')-1
        assert n==int(f['steps']) and cut[0]==0 and ((np.diff(cut)>=2)&(np.diff(cut)<=20)).all()
        assert np.array_equal(f['a'],f['proposal'][j,t-cut[j]])
        assert int(f['success'])==int(f['clauses'][-1].all())
        return dict(start=f['start'].tolist(),success=int(f['success']),steps=n,plans=len(cut),
                    goal=str(f['task_name']),first_command=f['a'][0].tolist())


def contrast(rows,a,b):
    groups=defaultdict(list);seeds=defaultdict(list);wins=losses=0
    for r in rows:
        d=r[a]['success']-r[b]['success'];groups[r['suite'],r['task']].append(d);seeds[r['seed']].append(d)
        wins+=d>0;losses+=d<0
    v=np.array([np.mean(x) for x in groups.values()])
    boot=np.random.default_rng(11491).choice(v,(10000,len(v)),replace=True).mean(1)
    return dict(n=len(rows),distinct_starts=len(groups),a=sum(r[a]['success'] for r in rows),
        b=sum(r[b]['success'] for r in rows),wins=wins,losses=losses,delta=float(v.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),
        seed_differences={k:sum(v) for k,v in seeds.items()},task_differences={f'{s}/{t}':sum(v) for (s,t),v in groups.items()})


def evaluate(root):
    assert (root/'strong_native.complete').is_file() and (root/'chart_audit.json').is_file()
    spec=read(root/'strong_protocol.json');mat={};native={};starts={};weights={}
    for stage,parent in [('original',root.parent),('charted',root)]:
        for seed in spec['seeds']:
            for rule,mode in [('turn','turn'),('turn','duration_draw'),('direct','direct')]:
                tag=f'{rule}_{seed}';p=parent/'strong_models'/f'{tag}.pt';lock=p.with_suffix('.json')
                ck=read(lock);weight=sha(p);assert weight==ck['weight'] and ck['initial_weight']==spec['parents'][str(seed)]
                assert ck['initial_parity']['native_command_max_abs']==ck['initial_parity']['memory_max_abs']==0
                if stage=='original':assert weight==spec['baseline'][tag]
                else:
                    assert ck['protocol']==sha(root/'strong_protocol.json')
                    assert read(root/'chart_audit.json')[tag]['weight']==weight
                weights[stage+'/'+tag]=weight
                for c in spec['cases']:
                    s,t,i=c['suite'],c['task'],c['init'];key=(s,t,i,seed)
                    dest=f'{tag}_{mode}/{s}_t{t:02d}_i{i:02d}.npz';file=parent/'strong_native'/dest
                    value=episode(file,c,weight,sha(lock))
                    assert starts.setdefault(key[:3],value['start'])==value['start']
                    native[stage+'/'+dest]=sha(file)
                    mat.setdefault(key,dict(**c,seed=seed))[stage+'_'+mode]=value
    assert len(mat)==120 and len(starts)==40 and len(native)==720
    assert len(list((root/'strong_native').glob('*/*.npz')))==360
    rows=list(mat.values());groups={'all':rows,'familiar':[v for v in rows if v['suite']!='10'],'excluded':[v for v in rows if v['suite']=='10']}
    stats={};paired={}
    for mode in ('original_turn','charted_turn','original_duration_draw','charted_duration_draw','original_direct','charted_direct'):
        stats[mode]={}
        for part,data in groups.items():
            v=[r[mode] for r in data];n=sum(r['steps'] for r in v);calls=sum(r['plans'] for r in v)
            stats[mode][part]=dict(n=len(v),success=sum(r['success'] for r in v),ticks=n,plans=calls,
                 plans_per_100_controls=100*calls/n,mean_per_episode_rate=float(np.mean([r['plans']/r['steps'] for r in v])))
    for a,b in [('charted_turn','original_turn'),('charted_turn','charted_duration_draw'),('original_turn','original_duration_draw'),
                ('charted_direct','original_direct'),('charted_turn','charted_direct'),('charted_duration_draw','original_duration_draw')]:
        paired[a+' vs '+b]={k:contrast(r,a,b) for k,r in groups.items()}
    save(root/'case_matrix.json',rows);save(root/'paired_file_hashes.json',native)
    save(root/'summary.json',dict(new_native=360,reference_native=360,distinct_starts=40,outcomes=stats,paired=paired,
        note="Task-clustered paired intervals across enrolled tasks with three seeds and one start per task. Original trajectories were known before chart registration. Planner rates measured on actual paths."))
    save(root/'verified.json',dict(protocol=sha(root/'strong_protocol.json'),weights=weights,
        new_paths=360,reference_paths=360,initial_fingerprints=40,paired_hashes=sha(root/'paired_file_hashes.json'),
        matrix=sha(root/'case_matrix.json'),summary=sha(root/'summary.json'),chart_audit=sha(root/'chart_audit.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);evaluate(p.parse_args().root)
