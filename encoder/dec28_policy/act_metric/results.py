"""Verify complete fixed-clock deployment, source-matched fits and paired native success."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

FAMILIAR=('spatial','object','goal')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def read(path):
    return json.loads(path.read_text())
def write(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)
def report(root):
    reg=read(root/'protocol.json');lock=read(root/'lock.json');models={}
    for path in sorted((root/'models').glob('*.json')):
        row=read(path);key=path.stem
        assert row['sha256']==lock['motor'][key]==sha(path.with_suffix('.pt'))
        assert row['registration']==lock['protocol']==sha(root/'protocol.json')
        assert row['parent']==reg['inputs'][f"models/predictive_{row['seed']}.pt"]
        assert row['training']==3000 and row['batch']==24 and row['source_windows']==72000
        assert row['chosen']==int(min(row['validation'],key=lambda k:row['validation'][k]['fixed']))
        models[key]=row
    assert len(models)==len(list((root/'models').glob('*.pt')))==8
    for seed in reg['seeds']:
        assert len({v['batches_sha256'] for v in models.values() if v['seed']==seed})==1
        original=np.array(models[f'original_{seed}']['scale']);permuted=np.array(models[f'permuted_{seed}']['scale'])
        assert np.array_equal(np.sort(original),np.sort(permuted)) and not np.array_equal(original,permuted)
        assert np.all(np.array(models[f'white_{seed}']['scale'])==1)
    native=[];costs={};pairing={};seal=sha(root/'lock.json')
    for case in reg['cases']:
        tag=f"{case['suite']}_{case['task']}_{case['init']}"
        resets=set();ports=set()
        for seed in reg['seeds']:
            for arm in reg['arms']:
                mode=f'{arm}_{seed}';path=root/'test'/f'{tag}_{mode}.npz'
                with np.load(path,allow_pickle=False) as d:
                    assert all(d[k].item()==val for k,val in case.items())
                    assert str(d['condition'])==mode and str(d['lock'])==seal and str(d['weight'])==lock['motor'][mode]
                    t=int(d['steps']);h=int(d['horizon']);success=bool(d['success'])
                    assert 0<t<=h and (success or t==h)
                    assert d['actions'].shape==(t,7) and d['q'].shape==(t,8)
                    assert np.isfinite(d['q']).all() and np.isfinite(d['actions']).all()
                    assert np.array_equal(d['calls'],np.arange(0,t,10))
                    frames=d['frames'];assert frames[0]==0 and frames[-1]==t and all(np.diff(frames)>0) and len(frames)==len(d['rgb'])
                    resets.add((str(d['physics']),str(d['camera'])));ports.add(int(d['port']))
                    native.append(dict(**case,arm=arm,seed=seed,success=int(success),steps=t,plans=len(d['calls']),instruction=str(d['instruction']),file=path.name))
                    costs[(case['suite'],case['task'],seed,arm)]=int(success)
        pairing[tag]=dict(physical_and_camera_starts=len(resets),worker_ports=sorted(ports))
    assert len(native)==len(list((root/'test').glob('*.npz')))==reg['native']==400
    assert all(d['physical_and_camera_starts']==1 and len(d['worker_ports'])==1 for d in pairing.values()),pairing
    def count(group):
        return {arm:dict(goals=sum(r['success'] for r in group if r['arm']==arm),runs=sum(r['arm']==arm for r in group),
                plans=sum(r['plans'] for r in group if r['arm']==arm),steps=sum(r['steps'] for r in group if r['arm']==arm)) for arm in reg['arms']}
    def compare(suites,a,b):
        blocks=np.array([[[costs[(s,t,k,a)]-costs[(s,t,k,b)] for k in reg['seeds']] for t in range(10)] for s in suites])
        rng=np.random.default_rng(29155);sample=rng.integers(0,10,(len(suites),12000,10))
        effect=blocks.mean(2)[np.arange(len(suites))[:,None,None],sample].mean((0,2))*100
        by_seed={}
        for j,seed in enumerate(reg['seeds']):
            d=blocks[:,:,j];draws=d[np.arange(len(suites))[:,None,None],sample].mean((0,2))*100
            by_seed[str(seed)]=dict(gained=int((d>0).sum()),lost=int((d<0).sum()),paired_episodes=d.size,
                                   delta_pp=float(d.mean()*100),interval_pp=np.percentile(draws,[2.5,97.5]).tolist())
        return dict(gained=int((blocks>0).sum()),lost=int((blocks<0).sum()),paired_episodes=blocks.size,by_seed=by_seed,
            delta_pp=float(blocks.mean()*100),interval_pp=np.percentile(effect,[2.5,97.5]).tolist(),
            task_gains={s:{str(t):int(blocks[i,t].sum()) for t in range(10)} for i,s in enumerate(suites)})
    groups={'familiar':FAMILIAR,'withheld':('10',)}
    metrics={g:dict(total=count([r for r in native if r['suite'] in suites]),
                seed={str(seed):count([r for r in native if r['suite'] in suites and r['seed']==seed]) for seed in reg['seeds']},
                contrasts={a+'_vs_'+b:compare(suites,a,b) for a,b in [('original',b) for b in ('white','permuted','fixed','prior')]+[('fixed','prior'),('white','fixed'),('permuted','fixed')]})
             for g,suites in groups.items()}
    by_suite={s:count([r for r in native if r['suite']==s]) for s in (*FAMILIAR,'10')}
    source=read(root/'diagnostics/cross_metric.json')
    assert set(source)==set(models) and all(s['validation']['episodes']==131 and s['unseen']['episodes']==379 for s in source.values())
    source_table={key:dict(chosen=v['chosen'],heldout=v['heldout']['fixed'],grad=v['gradient'],source_windows=v['source_windows'],
        alternative_plans=v['alternative_plans'],prior_swap=source[key]['unseen']['swap']) for key,v in models.items()}
    write(root/'trials.json',native)
    write(root/'audit.json',dict(groups=metrics,suites=by_suite,sources=source_table,pairing=pairing,method='Within-suite task bootstrap, 12000 draws, both motor seeds retained together. One native initial state per instruction.',n=len(native)))
    return native
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args();report(args.root)
