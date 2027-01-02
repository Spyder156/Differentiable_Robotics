"""Validate native records and summarize paired official tasks and paid clock usage."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

BASE=Path(os.environ.get("AKTOK_ARCHIVE","/media/raghav/HardDrive1/ActionTokenisation"))/"full_pi_pilot"
NATIVE=BASE/"native"


def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        while chunk:=f.read(2**20):h.update(chunk)
    return h.hexdigest()


def cases(path,protocol):
    receipt=json.loads((path/'verified.json').read_text())
    assert receipt['registration']==digest(NATIVE/'registration.json') and len(receipt['files'])==16
    result={}
    for row in protocol['cases']:
        cid=row['id'];p=path/(cid+'.npz')
        assert digest(p)==receipt['files'][cid]
        with np.load(p,allow_pickle=False) as d:
            assert json.loads(str(d['case']))==row and str(d['checkpoint_sha'])==receipt['checkpoint_sha']
            np.testing.assert_array_equal(d['a'],np.clip(d['requested'],-1,1))
            launches=d['open'];a=d['a'];ticks=np.arange(len(a));n=len(ticks)
            apply=np.searchsorted(launches,ticks,side='right')-1;age=ticks-launches[apply]
            np.testing.assert_array_equal(age,d['age']);np.testing.assert_array_equal(d['plans'][apply,age],d['requested'])
            assert d['terminal_flags'].all()==bool(d['goal']) and (bool(d['goal']) or n==row['horizon'])
            for start in range(0,n-n%10,10):
                phase=launches[(launches>=start)&(launches<start+10)]-start
                assert len(phase)==2 and phase[0]==0 and 2<=phase[1]<=8
                if path.parent.name=='stock' or path.parent.name.endswith('_at_fixed'):assert phase[1]==5
            result[cid]=dict(init=d['initial'].tolist(),goal=int(d['goal']),steps=n,calls=len(launches),
                       n_clipped=int(np.any(a!=d['requested'],axis=1).sum()),suite=row['suite'],task=row['task'],
                       layout=row['layout'],raw_sha=receipt['files'][cid],seconds_inference=float(d['time_s'].sum()))
    return result


def comparisons(x,y):
    keys=sorted(x);assert keys==sorted(y)
    tasks=sorted({(x[k]['suite'],x[k]['task']) for k in keys})
    d=np.array([[x[k]['goal']-y[k]['goal'] for k in keys if (x[k]['suite'],x[k]['task'])==t] for t in tasks])
    rng=np.random.default_rng(420527);ci=np.quantile(d[rng.integers(len(tasks),size=(10000,len(tasks)))].mean((1,2)),[.025,.975])
    return dict(n=len(keys),left=sum(v['goal'] for v in x.values()),right=sum(v['goal'] for v in y.values()),
                exact_initial=sum(x[k]['init']==y[k]['init'] for k in keys),wins=int((d>0).sum()),losses=int((d<0).sum()),
                delta=float(d.mean()),whole_instruction_bootstrap95=ci.tolist())


def main():
    protocol=json.loads((NATIVE/'registration.json').read_text());rows={};effects={}
    for p in sorted((NATIVE/'trials').glob('*/*/verified.json')):
        tag=p.parent.parent.name;step=p.parent.name
        if len(list(p.parent.glob('*.npz')))<16:continue
        rows.setdefault(step,{})[tag]=cases(p.parent,protocol)
    for step,conditions in rows.items():
        for a,b in [('turn','stock'),('turn','turn_at_fixed'),('mixed_fixed','stock')]:
            if a in conditions and b in conditions:effects[step+':'+a+'-'+b]=comparisons(conditions[a],conditions[b])
    summary={}
    for step,methods in rows.items():
        summary[step]={}
        for name,table in methods.items():
            summary[step][name]={scope:dict(goals=sum(r['goal'] for r in samples),cases=len(samples),controls=sum(r['steps'] for r in samples),queries=sum(r['calls'] for r in samples))
                for scope,samples in [('all',list(table.values())),('source_instructions',[r for r in table.values() if r['suite']!='10']),('held_instructions',[r for r in table.values() if r['suite']=='10'])]}
    data=dict(roster_sha=digest(NATIVE/'registration.json'),trajectories=sum(len(t) for g in rows.values() for t in g.values()),summary=summary,comparisons=effects,cases=rows)
    path=NATIVE/'scores.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


if __name__=="__main__": main()
