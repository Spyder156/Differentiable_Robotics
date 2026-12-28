"""Independent closed-loop confirmation with exactly one motor per fit seed."""
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from conditioned import ActivePlan,alternatives,distribution,frozen_motor
from native import Vision,Online,branch,write_json
from sim_client import Sim
from study import HISTORY,TOTAL,SEEDS,KINDS
from collections import deque
from report import cluster

def cases(parent='fixed'):
    tasks=[('10',i) for i in range(10)]+[('90',i) for i in (24,50)]
    tasks.extend((s,i) for s in ('spatial','object','goal') for i in (2,7))
    initials=(11,31) if parent=='fixed' else (13,41)
    return [((s,t,i,seed,'active',list(KINDS)),cond) for i in initials
            for s,t in tasks for seed in SEEDS for cond in ('clean','pulse')]

def parity(assets,vision,nets):
    row=json.loads((assets/'multichunk/cache/manifest.json').read_text())['splits']['train'][2]
    with np.load(assets/'encoder_v1c/features_all'/row['file']) as f:
        z,q,a=[torch.from_numpy(f[k][:75]).float().cuda() for k in ('trained','state','actions')]
    t0=24;ix=torch.arange(t0-HISTORY,t0+TOTAL,device=z.device)
    lang=vision.text[row['task']]
    results={}
    for k in ('direct','geometry'):
        motor,head=nets['active',k,11]
        mixed,h,tok,cost=alternatives(motor,(z[ix][None],q[ix][None],a[ix-1][None],lang[None],a[ix[HISTORY:]][None]))
        _,cut=distribution(head(mixed,h,tok));expected=6+int(cut)
        live=Online(motor,lang,k,clock_head=head)
        live.prior=deque([((z[i:i+1]-motor.zm)/motor.zs,q[i:i+1],a[i-1:i]) for i in range(t0-HISTORY,t0)],maxlen=HISTORY)
        for t in range(TOTAL):
            live.cmd=a[t0+t-1:t0+t];live.step(z[t0+t],q[t0+t].cpu().numpy(),t)
        if live.cuts!=[0,expected]:raise ValueError((k,expected,live.cuts))
        results[k]=live.cuts
    return results

@torch.inference_mode()
def run(root,assets,lane,lanes,parent):
    prefix='conditioned' if parent=='fixed' else 'coverage'
    target=root/(prefix+'_native');target.mkdir(exist_ok=True)
    vision=Vision(assets)
    ns=json.loads((root/'new_words.json').read_text())
    with np.load(root/'new_language.npz') as f:
        text=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
    n=len(vision.text);vision.text=torch.cat([vision.text,torch.from_numpy(text).to(vision.text)])
    for i,row in enumerate(ns):vision.ids[vision.clean(row['instruction'])]=n+i
    nets={}
    for seed in SEEDS:
        motor=frozen_motor(root,seed,parent);nets['active','fixed',seed]=motor
        for kind in ('geometry','direct'):
            head=ActivePlan(kind).cuda().eval()
            reader_path=root/('conditioned' if parent=='fixed' else 'coverage_readers')
            head.load_state_dict(torch.load(reader_path/f'{kind}_{seed}.pt',weights_only=True))
            nets['active',kind,seed]=(motor,head)
    pa=parity(assets,vision,nets);write_json(root/f'{prefix}_parity_{lane}.json',pa)
    sims=[]
    try:
        base_port=22930 if parent=='fixed' else 23000
        for j in range(3):sims.append(Sim(port=base_port+lane*5+j,server=str(root/'code/sim_server.py'),log=str(root/f'{prefix}_sim_{lane}_{j}.log')))
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i,(case,condition) in enumerate(cases(parent)):
                if i%lanes==lane:branch(root,sims,pool,vision,nets,case,condition,folder=target.name)
    finally:
        for s in sims:s.close()
    (root/f'{prefix}_lane{lane}.complete').write_text('ok')

def summarize(root,parent):
    allrows=[]
    prefix='conditioned' if parent=='fixed' else 'coverage'
    for (suite,t,i,seed,regime,modes),cond in cases(parent):
        p=root/(prefix+'_native')/f'{suite}_{t:02}_{i:02}_{regime}_{seed}_{cond}.npz'
        with np.load(p) as f:
            record=dict(task=f'{suite}_{t}',init=i,seed=seed,group='heldout' if suite in ('10','90') else 'source',condition=cond,digest=str(f['initial']))
            for mode in modes:
                cuts=f[mode+'_cuts'];length=int(f[mode+'_steps'])
                if any(sum((cuts>=b)&(cuts<b+TOTAL))!=2 for b in range(0,length-TOTAL+1,TOTAL)):raise ValueError(p)
                record[mode]=int(f[mode+'_success'])
            allrows.append(record)
    if len(allrows)*3!=648:raise ValueError('cohort mismatch')
    fingerprints={}
    for row in allrows:
        k=(row['task'],row['init'])
        if k in fingerprints and fingerprints[k]!=row['digest']:raise ValueError('Reset drift')
        fingerprints[k]=row['digest']
    results={}
    for group in ('source','heldout','90'):
        for cond in ('all','clean','pulse'):
            rows=[r for r in allrows if (r['group']==group or (group=='90' and r['task'].startswith('90_'))) and (cond=='all' or r['condition']==cond)]
            ts=np.array([r['task'] for r in rows]);arms={k:np.array([r[k] for r in rows]) for k in KINDS}
            results[group+'_'+cond]=dict(counts={k:int(v.sum()) for k,v in arms.items()},n=len(rows),tasks=len(set(ts)),
               comparison={k:dict(**cluster(arms['geometry']-arms[k],ts),geometry_only=int(np.sum(arms['geometry']>arms[k])),
                   other_only=int(np.sum(arms['geometry']<arms[k]))) for k in ('fixed','direct')})
    write_json(root/(prefix+'_native_results.json'),dict(results=results,rollouts=len(allrows)*3,records=allrows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--assets',type=Path,default=Path('/workspace/aktok'));p.add_argument('--lane',type=int,default=0);p.add_argument('--lanes',type=int,default=1);p.add_argument('--summary',action='store_true')
    p.add_argument('--parent',choices=['fixed','coverage'],default='fixed')
    a=p.parse_args();torch.set_num_threads(1)
    if a.summary:summarize(a.root,a.parent)
    else:run(a.root,a.assets,a.lane,a.lanes,a.parent)
