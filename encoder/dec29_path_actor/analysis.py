"""Verify all online decisions and estimate matched endpoint effects by instruction."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def verify(root):
    spec=json.loads((root/'protocol.json').read_text());lock=json.loads((root/'lock.json').read_text());seal=sha(root/'lock.json')
    for name,digest in spec['inputs'].items():assert sha(root/'inputs'/name)==digest
    for name,digest in lock['scripts'].items():assert sha(root/'code'/name)==digest
    for model,digest in lock['models'].items():assert sha(root/'models'/(model+'.pt'))==digest
    records={};pairing={};case_info={};forks=[];max_angle=0.;tot_blocks=0;examples=[]
    for case in spec['cases']:
        sid=(case['suite'],case['task'],case['init']);tag='_'.join(map(str,sid));starts=set();ports=set()
        for seed in spec['seeds']:
            traces={}
            for mode in spec['methods']:
                f=f'{tag}_{seed}_{mode}';p=root/'test'/(f+'.npz');receipt=json.loads((root/'receipts'/(f+'.json')).read_text())
                assert receipt['sha256']==sha(p) and receipt['bytes']==p.stat().st_size
                with np.load(p,allow_pickle=False) as d:
                    assert d['lock']==seal and all(d[k].item()==v for k,v in case.items()) and d['seed']==seed and d['mode']==mode
                    calls=d['calls'];n=int(d['steps']);start=(str(d['start']),str(d['camera']));starts.add(start);ports.add(int(d['port']));ok=int(d['success'])
                    assert ok or n==int(d['horizon']);assert 0<n<=int(d['horizon'])
                    assert d['q'].shape==(n,8) and d['action'].shape==(n,7) and d['mixed'].shape==(n,192)
                    for k in ('q','action','mixed','feedback','token'):assert np.isfinite(d[k]).all()
                    assert d['frames'][-1]==n and len(d['frames'])==len(d['rgb'])
                    expected=[]
                    for st in range(0,n,20):
                        expected.append(st);end=min(n,st+20);indices=np.arange(st+6,min(st+15,end))
                        if mode in ('fixed','prior','geometry_fixed'):split=st+10
                        else:
                            score=d['score'][indices]>=float(d['threshold']);eligible=indices[score|(indices==st+14)]
                            split=int(eligible[0]) if len(eligible) else n
                        if split<end:expected.append(split)
                    assert np.array_equal(calls,expected) and d['token'].shape==(len(calls),140)
                    full=n//20;tot_blocks+=full;assert sum(calls<full*20)==2*full
                    fresh=d['fresh'];tok=d['token']
                    assert np.array_equal(tok[calls%20==0],fresh[calls%20==0])
                    seconds=np.flatnonzero(calls%20!=0)
                    if mode=='geometry_previous':assert np.array_equal(tok[seconds],tok[seconds-1])
                    elif mode=='geometry_zero':assert np.all(tok[seconds]==0)
                    else:assert np.array_equal(tok,fresh)
                    if mode!='prior' and n>2:
                        m=d['mixed'].astype('float64');v=np.diff(m,axis=0);den=np.maximum(np.linalg.norm(v[1:],axis=1),1e-6)*np.maximum(np.linalg.norm(v[:-1],axis=1),1e-6)
                        turn=(1-np.sum(v[1:]*v[:-1],axis=1)/den)*.5
                        error=float(np.max(abs(turn-d['turn'][2:])));max_angle=max(max_angle,error)
                        assert error<1e-4,(p.name,error)
                    applied=d['action'];assert np.all(abs(applied[:,:6])<=1) and np.all(abs(applied[:,-1])==1)
                    assert np.all(d['feedback'][calls]==0)
                    r=dict(**case,seed=seed,mode=mode,success=ok,steps=n,calls=len(calls),full_blocks=full,
                        phases=(calls[seconds]%20).tolist(),nonzero_feedback=int((np.abs(d['feedback']).max(1)>1e-7).sum()),
                        mean_abs_feedback=float(np.abs(d['feedback']).mean()),file=p.name,instruction=str(d['instruction']))
                    records[(*sid,seed,mode)]=r;case_info[tag]=r['instruction']
                    traces[mode]=(calls,d['q'],applied,tok,fresh,d['mixed'])
            base=traces['geometry']
            for mode in ('geometry_fixed','geometry_previous','geometry_zero'):
                alt=traces[mode];n=min(len(base[1]),len(alt[1]))
                if mode=='geometry_fixed':
                    changes=sorted(set(base[0][base[0]<n]).symmetric_difference(set(alt[0][alt[0]<n])));t=changes[0] if changes else n
                else:
                    t=next((x for x in base[0] if x%20 and x<n),n)
                pre_actions=np.array_equal(base[2][:t],alt[2][:t]);pre_sensor=np.array_equal(base[1][:min(t+1,n)],alt[1][:min(t+1,n)])
                same_visual=np.array_equal(base[5][:min(t+1,n)],alt[5][:min(t+1,n)])
                commanded=int(np.any(base[2][:n]!=alt[2][:n]))
                forks.append(dict(suite=sid[0],task=sid[1],init=sid[2],seed=seed,variant=mode,possible_tick=int(t),matched_pre_action=pre_actions,
                    matched_pre_state=pre_sensor,matched_pre_mixed=same_visual,changed_action=commanded,early_end=bool(t==n)))
        assert len(starts)==1 and len(ports)==1
        pairing[tag]=dict(same_initial_inputs=21,port=list(ports)[0],start=next(iter(starts))[0])
    assert len(records)==len(list((root/'test').glob('*.npz')))==504
    def table(rows):
        out={}
        for mode in spec['methods']:
            rr=[x for x in rows if x['mode']==mode];phases=[v for x in rr for v in x['phases']]
            out[mode]=dict(goals=sum(x['success'] for x in rr),total=len(rr),plans=sum(x['calls'] for x in rr),steps=sum(x['steps'] for x in rr),
                complete_blocks=sum(x['full_blocks'] for x in rr),nonzero_feedback=sum(x['nonzero_feedback'] for x in rr),mean_abs_feedback=float(np.average([x['mean_abs_feedback'] for x in rr],weights=[x['steps'] for x in rr])),
                phases=np.bincount(np.array(phases)-6,minlength=9).tolist(),mean_phase=float(np.mean(phases)),early_or_late=int(sum(v!=10 for v in phases)))
        return out
    def contrast(suites,a,b):
        blocks=np.array([[[[records[s,t,i,k,a]['success']-records[s,t,i,k,b]['success'] for i in spec['inits']] for k in spec['seeds']] for t in spec['tasks']] for s in suites])
        delta=blocks.mean((2,3));rng=np.random.default_rng(29131);ix=rng.integers(0,len(spec['tasks']),(len(suites),12000,len(spec['tasks'])))
        sample=delta[np.arange(len(suites))[:,None,None],ix].mean((0,2))*100
        return dict(gain=int((blocks>0).sum()),loss=int((blocks<0).sum()),delta_pp=float(blocks.mean()*100),ci=np.percentile(sample,[2.5,97.5]).tolist(),
            per_seed=[{'seed':seed,'gain':int((blocks[:,:,j]>0).sum()),'loss':int((blocks[:,:,j]<0).sum())} for j,seed in enumerate(spec['seeds'])])
    groups={}
    for key,ss in dict(familiar=['spatial','object','goal'],heldout=['10']).items():
        rows=[x for x in records.values() if x['suite'] in ss]
        groups[key]=dict(total=table(rows),per_seed={str(k):table([r for r in rows if r['seed']==k]) for k in spec['seeds']},
                         contrasts={b:contrast(ss,'geometry',b) for b in spec['methods'] if b!='geometry'})
    summary=dict(native=len(records),actual_starts=24,matched_initials=pairing,groups=groups,per_suite={s:table([x for x in records.values() if x['suite']==s]) for s in spec['suites']},
                 full_blocks=tot_blocks,angle_max_abs=max_angle,first_forks=forks,case_names=case_info)
    dump(root/'trial_table.json',list(records.values()));dump(root/'summary.json',summary)
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);verify(p.parse_args().root)
