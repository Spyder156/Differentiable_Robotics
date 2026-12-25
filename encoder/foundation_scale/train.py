"""Matched-compute and proportional-exposure fits on nested real-motor cost panels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from base_fit import Head,calibrate,choice,probabilities


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root,rows):
    data=[]
    for row in rows:
        with np.load(root/'windows'/(row['name']+'.npz')) as x,np.load(root/'costs'/(row['name']+'.npz')) as y:
            data.append((x['z'],x['q'],x['prev'],y['cost']))
    return tuple(torch.as_tensor(np.stack(col),device='cuda',dtype=torch.float32) for col in zip(*data))


def schedules(level):
    proportional={1:(50,150,300),4:(200,600,1200),8:(400,1200,2400)}[level]
    return {'matched':(100,300,600),'exposure':proportional}


def fit(root):
    spec=json.loads((root/'protocol.json').read_text())
    val=load(root,[r for r in spec['windows'] if r['split']=='calibration'])
    heads=root/'heads';heads.mkdir(exist_ok=True);members={}
    for level in (1,4,8):
        rows=[r for r in spec['windows'] if r['split']=='train' and r['level']<=level]
        z,q,prev,cost=load(root,rows);center=cost-cost.amin(1,keepdim=True)
        scaled=center/center.amax(1).median().clamp_min(.003)
        track=schedules(level);steps=sorted({x for v in track.values() for x in v})
        for mode in ('geometry','free'):
            for seed in (11,22,33):
                torch.manual_seed(seed);net=Head(mode).cuda();x=net.features(z,q,prev)
                net.mean.copy_(x.mean((0,1)));net.std.copy_(x.std((0,1)).clamp_min(.002))
                opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.003);best={}
                for n in range(1,max(steps)+1):
                    ids=torch.randint(len(z),(48,),device='cuda')
                    prob=probabilities(net.logits(z[ids],q[ids],prev[ids]));target=(-scaled[ids]/.45).softmax(1)
                    loss=(prob*scaled[ids]).sum(1).mean()-.15*(target*prob.clamp_min(1e-8).log()).sum(1).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                    if n not in steps:continue
                    with torch.no_grad():s=calibrate(net,val)
                    for tag,allowed in track.items():
                        if n not in allowed or (tag in best and not s<best[tag]):continue
                        out=heads/f'{tag}_{level}';out.mkdir(exist_ok=True)
                        p=out/f'{mode}_{seed}.pt';torch.save(dict(mode=mode,weights=net.state_dict(),threshold=s[-1],step=n),p)
                        best[tag]=s
                        members[str(p.relative_to(heads))]=dict(sha256=sha(p),validation_cost=s[0],step=n)
                print(level,mode,seed,best,flush=True)
        del z,q,prev,cost,center,scaled,x
    for tag in ('matched','exposure'):
        for level in (1,4,8):
            folder=heads/f'{tag}_{level}'
            subset={p.name:members[str(p.relative_to(heads))] for p in folder.glob('*.pt')}
            if len(subset)!=6:raise ValueError('Missing frozen seed')
            (folder/'lock.json').write_text(json.dumps(dict(heads=subset,source_windows=level*240,cal_windows=54,protocol=sha(root/'protocol.json')),indent=2))
    lock=dict(heads=members,protocol=sha(root/'protocol.json'),fit=sha(Path(__file__)),scales=[240,960,1920])
    (heads/'lock.json').write_text(json.dumps(lock,indent=2))


@torch.no_grad()
def evaluate(root):
    spec=json.loads((root/'protocol.json').read_text());rows=[r for r in spec['windows'] if r['split']=='test']
    z,q,a,c=load(root,rows);idx=np.arange(len(c));c=c.cpu().numpy();report={};selections={}
    ref=torch.tensor([2]*len(rows),device='cuda')
    def summarize(selected,other):
        d=c[idx,selected]-c[idx,other];tasks=sorted({r['task'] for r in rows})
        vals=np.array([d[[j for j,r in enumerate(rows) if r['task']==t]].mean() for t in tasks])
        samples=np.random.default_rng(251225).choice(vals,(10000,len(vals))).mean(1)
        return dict(mean=float(c[idx,selected].mean()),macro_difference=float(vals.mean()),task_95=np.quantile(samples,[.025,.975]).tolist())
    for tag in ('matched','exposure'):
        report[tag]={};selections[tag]={}
        for level in (1,4,8):
            group={};selections[tag][level]={};folder=root/'heads'/f'{tag}_{level}';lock=json.loads((folder/'lock.json').read_text())
            for mode in ('geometry','free'):
                scores=[];gap=0.
                for seed in (11,22,33):
                    p=folder/f'{mode}_{seed}.pt'
                    if sha(p)!=lock['heads'][p.name]['sha256']:raise ValueError('Frozen head differs')
                    ck=torch.load(p,map_location='cuda',weights_only=True);net=Head(mode).cuda().eval();net.load_state_dict(ck['weights'])
                    # Process each history exactly as the native singleton path does.
                    all_rows=[]
                    for i in range(len(rows)):
                        query=[]
                        for d in range(6,10):
                            ins=[v[i:i+1,:16+d] for v in (z,q,a)]
                            query.append(net.scores(*ins)[0,-1]+.55*(d-8)-ck['threshold'])
                        all_rows.append(torch.stack(query))
                    single=torch.stack(all_rows);scores.append(single)
                    full=net.logits(z,q,a)-ck['threshold'];gap=max(gap,float((single-full).abs().max()))
                selected=choice(torch.stack(scores).mean(0)).cpu().numpy();selections[tag][level][mode]=selected
                group[mode]=dict(**summarize(selected,ref.cpu().numpy()),durations=np.bincount(selected,minlength=5).tolist(),
                    exact_prefix_max_float32_delta=gap,chosen=selected.tolist())
            report[tag][str(level*240)]=group
        small=selections[tag][1];large=selections[tag][8]
        report[tag]['large_vs_small']={mode:summarize(large[mode],small[mode]) for mode in ('geometry','free')}
        report[tag]['large_geo_vs_free']=summarize(large['geometry'],large['free'])
    result=dict(n=len(rows),task_ids=[r['task'] for r in rows],keys=[r['name'] for r in rows],fixed8=float(c[:,2].mean()),
                oracle=float(c.min(1).mean()),results=report)
    (root/'heads/test.json').write_text(json.dumps(result,indent=2))
    print({k:v['large_vs_small'] for k,v in report.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('stage',choices=['fit','evaluate'])
    a=p.parse_args();(fit if a.stage=='fit' else evaluate)(a.root)
