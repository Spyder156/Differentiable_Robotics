"""Independently verify both 120-episode warm-up fits and their fresh whole-task effects."""
from collections import defaultdict
import csv,time
import numpy as np
from score import DEFAULT,read,sha,save
from wide_score import deterministic_digest
def verify(root):
    f=root/'warm';cap=read(f/'allocation.json');end=read(f/'native_complete.json')
    if not cap['start']:
        assert end['source']==end['held']==0
        save(f/'verified.json',end|dict(allocation=cap,protocol=sha(f/'protocol.json')));return
    assert end==dict(source=240,held=320)
    lock=read(f/'weight_lock.json');assert lock['roster']==sha(f/'roster.json') and lock['protocol']==sha(f/'protocol.json')
    roster=read(f/'roster.json')['cases'];src=read(root/'registry/source_starts.json')['cases'];arms=['native_return','geometry_return']
    source=[];pairs=defaultdict(set);manifest={}
    for arm in arms:
        for j,(step,layout) in enumerate(((10000,3),(10000,13),(40000,23))):
            name=f'{arm}_wave{j}';weight=f/'models'/(name+'.pt');meta=read(weight.with_suffix('.json'));base=root/'models'/f'{arm}_{step}_bc.pt'
            assert sha(weight)==meta['sha256'] and sha(base)==meta['imitation_parent']
            assert deterministic_digest(weight)==deterministic_digest(base)==meta['executor']
            ledger=f/'return'/name;law=sha(ledger/'initial_law.pt');assert meta['initial_law']==law
            cs=[c for c in src if c['layout']==layout];assert len(cs)==40
            for start in range(0,40,8):
                g=read(ledger/f'group_{start}.json');assert g['before']==law and g['after']==sha(ledger/f'group_{start}.pt') and g['conditional_action_drift']==0
                for c in cs[start:start+8]:
                    p=f/'runs/source'/name/(c['id']+'.npz');d=read(p.with_suffix('.json'));rs=sha(p)
                    assert d['raw_sha256']==rs and d['checkpoint_sha256']==law and d['success']==int(all(d['goals']))
                    original_step=(2500,10000,40000)[j];primary=read(root/'runs/source'/arm/str(original_step)/(c['id']+'.json'))
                    assert primary['noise']==d['noise'] and d['initial_sha256']==primary['initial_sha256'] and d['sensors_sha256']==primary['sensors_sha256']
                    with np.load(p) as t:assert np.array_equal(t['coefficient'],np.full(d['plans'],2*d['success']-1))
                    manifest[str(p.relative_to(f))]=rs
                    source.append(dict(arm=arm,wave=j,motor_step=step,case_id=c['id'],success=d['success'],plans=d['plans'],coefficient=2*d['success']-1))
                law=g['after']
    with (f/'source.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(source[0]));writer.writeheader();writer.writerows(source)
    values=defaultdict(dict);rows=[]
    for method,ck in lock['weights'].items():
        arm,kind=method.rsplit('_',1)
        actual_weight=root/'models'/f'{arm}_40000.pt' if kind=='original' else f/'models'/f'{arm}_wave2.pt'
        assert sha(actual_weight)==ck
        for c in roster:
            cid=c['id'];p=f/'runs/held'/method/(cid+'.npz');d=read(p.with_suffix('.json'));v=sha(p)
            assert d['raw_sha256']==v and d['checkpoint_sha256']==ck and d['success']==int(all(d['goals'])) and d['noise']==c['noise']
            pairs[cid].add((d['initial_sha256'],d['sensors_sha256']));values[method][cid]=d['success'];manifest[str(p.relative_to(f))]=v
            with np.load(p) as t:
                la=t['launch'];n=len(t['action']);assert d['plans']==len(la) and n==d['controls']
                if arm=='native_return':assert np.array_equal(la,np.arange(0,n,10))
                else:
                    for block in range(n//60):assert sum((la>=block*60)&(la<(block+1)*60))==6
            rows.append(dict(family='act_warm',arm=method,seed=11,step=40000,case_id=cid,success=d['success'],control_steps=n,plans=len(la),initial_sha256=d['initial_sha256'],checkpoint_sha256=ck,raw_sha256=v))
    assert len(rows)==320 and len(source)==240 and len(pairs)==80 and all(len(v)==1 for v in pairs.values())
    stats={}
    for arm in arms:
        w=values[arm+'_warm'];old=values[arm+'_original'];d={cid:w[cid]-old[cid] for cid in w};cells=defaultdict(list)
        for cid,delta in d.items():cells[cid.rsplit('_i',1)[0]].append(delta)
        effects=[np.mean(t) for t in cells.values()];ci=np.quantile(np.random.default_rng(2844).choice(effects,(10000,40)).mean(1),[.025,.975])*100
        stats[arm]=dict(warm=sum(w.values()),original=sum(old.values()),n=80,wins=sum(v>0 for v in d.values()),losses=sum(v<0 for v in d.values()),warm_minus_original_pp=100*float(np.mean(effects)),task_bootstrap95_pp=ci.tolist())
    with (f/'held.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    sources={}
    for arm in arms:
        for j in range(3):
            z=[x for x in source if x['arm']==arm and x['wave']==j]
            sources[f'{arm}_{j}']=dict(solves=sum(x['success'] for x in z),n=len(z),positive_chunks=sum(x['plans'] for x in z if x['success']),negative_chunks=sum(x['plans'] for x in z if not x['success']))
    save(f/'raw_checksums.json',manifest);save(f/'scores.json',dict(whole_task=stats,source=sources,exact_paired_fresh_cases=80))
    save(f/'verified.json',dict(source=240,updates_per_arm=15,held=320,protocol=lock['protocol'],roster=lock['roster'],weights=lock['weights'],scores_sha=sha(f/'scores.json'),case_sha=sha(f/'held.csv'),raw_manifest_sha=sha(f/'raw_checksums.json'),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
if __name__=='__main__':verify(DEFAULT)
