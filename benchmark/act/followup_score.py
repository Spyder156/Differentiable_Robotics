"""Check the preselected ACT replication or exact qualified native teacher-prefix study."""
import csv,time
from collections import defaultdict
import numpy as np
from score import DEFAULT,read,sha,save

def verify(root):
    f=root/'followup';selection=read(f/'selection.json');complete=read(f/'complete.json')
    selected=selection['selected'];assert complete['selected']==selected and selected==('seed22' if max(selection['source_success'].values())>=4 else 'rollin')
    if complete.get('skipped'):
        save(f/'verified.json',complete|dict(selection_sha=sha(f/'selection.json')));return
    r=f/selected;result=read(r/'native_complete.json');assert result==complete['result']
    if selected=='rollin':
        q=read(r/'profiles/teacher_qualification.json');assert len(q['rows'])==28 and q['eligible']==result['qualified']
    if not result['held']:
        assert result['qualified']==0 and result['source']==0
        save(f/'verified.json',dict(selected=selected,selection_sha=sha(f/'selection.json'),result=result,qualification_sha=sha(r/'profiles/teacher_qualification.json')));return
    source=list((r/'runs/source').glob('*/*/*.json' if selected=='seed22' else '*/*.json'));assert len(source)==result['source']
    sr=defaultdict(lambda:[0,0,0]);st=defaultdict(set)
    for p in source:
        x=read(p);b=p.with_suffix('.npz');assert sha(b)==x['raw_sha256']
        st[x['case_id']].add((x['initial_sha256'],x['sensors_sha256'],x.get('handoff_sha256')))
        with np.load(b) as d:
            assert len(d['action'])==x['controls'] and np.array_equal(d['coefficient'],np.full(x['plans'],2*x['success']-1))
        key=f"{x['arm']}_{x['stage']}" if selected=='seed22' else p.parent.name+'_'+x['case_id'].rsplit('_',1)[1]
        a=sr[key];a[0]+=1;a[1]+=x['success'];a[2]+=x['plans']
    assert all(len(x)==1 for x in st.values())
    lock=read(r/'weights_lock.json')['models'];cases=defaultdict(dict);initial=defaultdict(set);receipts={};rows=[]
    for p in (r/'runs/held').glob('*/*/*.json' if selected=='seed22' else '*/*.json'):
        x=read(p);b=p.with_suffix('.npz');ch=sha(b);method=p.parts[-3] if selected=='seed22' else p.parts[-2]
        assert ch==x['raw_sha256'] and x['checkpoint_sha256']==lock[method] and x['success']==int(all(x['goals']))
        cid=x['case_id'];cases[method][cid]=x['success'];initial[cid].add((x['initial_sha256'],x['sensors_sha256']))
        with np.load(b) as d:assert x['plans']==len(d['launch']) and x['controls']==len(d['action'])
        receipts[str(b.relative_to(r))]=ch;rows.append(dict(family='act_'+selected,arm=method,seed=x['seed'],step=40000,case_id=cid,success=x['success'],plans=x['plans'],control_steps=x['controls'],initial_sha256=x['initial_sha256'],checkpoint_sha256=x['checkpoint_sha256'],raw_sha256=ch))
    assert len(rows)==result['held'] and len(initial)==80 and all(len(x)==1 for x in initial.values()) and all(len(x)==80 for x in cases.values())
    for method,digest in lock.items():
        if selected=='seed22':weight=r/'models'/f'{method}_40000.pt'
        elif method.endswith('_original'):weight=root/'models'/(method.removesuffix('_original')+'_40000.pt')
        else:weight=r/'models'/(method+'.pt')
        assert sha(weight)==digest
    contrasts={}
    for m,a in cases.items():
        baseline=('native' if selected=='seed22' else m.replace('_rollin','_original'))
        if m==baseline:continue
        delta={cid:a[cid]-cases[baseline][cid] for cid in a};groups=defaultdict(list)
        for cid,value in delta.items():groups[cid.rsplit('_i',1)[0]].append(value)
        T=[np.mean(v) for v in groups.values()];ci=np.quantile(np.random.default_rng(22).choice(T,(10000,40)).mean(1),[.025,.975])*100
        contrasts[m]=dict(reference=baseline,pp=100*float(np.mean(T)),bootstrap_tasks95=ci.tolist(),wins=sum(v>0 for v in delta.values()),losses=sum(v<0 for v in delta.values()))
    with (f/'held.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(f/'scores.json',dict(selected=selected,success={m:sum(v.values()) for m,v in cases.items()},n=80,contrasts=contrasts,source_episodes_solves_plans=dict(sr)))
    save(f/'held_tape_sha.json',receipts)
    save(f/'verified.json',dict(selection_sha=sha(f/'selection.json'),selected=selected,result=result,scores_sha=sha(f/'scores.json'),csv_sha=sha(f/'held.csv'),tapes_sha=sha(f/'held_tape_sha.json'),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
if __name__=='__main__':verify(DEFAULT)
