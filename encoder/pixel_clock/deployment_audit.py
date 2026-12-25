"""Score each frozen visual model using singleton feature extraction and prefix-by-prefix inference."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from pixel_clock_model import MODES,PixelClock,choice,Scheduler
from evaluate import donor_order,paired,metrics
from train import read_data,sha,atomic


@torch.inference_mode()
def extract(net,raw):
    # Every camera call has the exact input shape used at native deployment.
    return torch.stack([net.vision(single) for single in raw.reshape(-1,64,64,3)]).reshape(len(raw),25,64)


@torch.inference_mode()
def margins(net,pixels,context,threshold):
    scores=[]
    for i in range(len(pixels)):
        per=[]
        for phase in range(6,10):
            n=16+phase;xs=[v[i:i+1,:n] for v in context]
            per.append(net.encoded_scores(pixels[i:i+1,:n],*xs)[0,-1]+.55*(phase-8)-threshold)
        scores.append(torch.stack(per))
    return torch.stack(scores).cpu().numpy()


@torch.inference_mode()
def native(bank,mode,rgb,ctx):
    selected=[]
    for i in range(len(rgb)):
        clk=Scheduler(mode,bank);pick=10
        for j in range(25):
            clk.observe_image(rgb[i,j]);t=j+1;cut,_=clk.tick(t,*(x[i,j] for x in ctx))
            if j>=15 and cut and t%16 in range(6,10):pick=t%16;break
        selected.append(pick-6)
    return np.array(selected)


def run(root):
    lock=json.loads((root/'models/lock.json').read_text());rows,raw,z,q,prev,_,cost=read_data(root)
    ids=[i for i,r in enumerate(rows) if r['split']=='test'];test=[rows[i] for i in ids];tasks=np.array([r['task'] for r in test])
    rgb=raw[ids];cpu_rgb=rgb.cpu().numpy();ctx=[x[ids] for x in (z,q,prev)];cost=cost[ids].cpu().numpy();ref=cost[:,2];donor=donor_order(test)
    book={};store={};audit={}
    for level in (8,1,4):
        arms={};by_mode={}
        for mode in MODES:
            bank=[];real=[];other=[]
            for seed in (11,22,33):
                name=f'L{level}/{mode}_s{seed}.pt';p=root/'models'/name
                if sha(p)!=lock['models'][name]:raise ValueError('Unsealed singleton model')
                ck=torch.load(p,weights_only=True,map_location='cuda');net=PixelClock(mode).cuda().eval();net.load_state_dict(ck['state'])
                features=extract(net,rgb);r=margins(net,features,ctx,ck['threshold']);d=margins(net,features[donor],ctx,ck['threshold'])
                real.append(r);other.append(d);bank.append((net,ck['threshold']))
            score=np.mean(real,axis=0);swap=np.mean(other,axis=0)
            m,pick,c=metrics(score,cost,ref,tasks);don,dp,dc=metrics(swap,cost,ref,tasks);by_mode[mode]=c
            if level==8:
                e=native(bank,mode,cpu_rgb,ctx);s=native(bank[:1],mode,cpu_rgb,ctx);ed=native(bank,mode,cpu_rgb[donor],ctx)
                single=choice(torch.from_numpy(real[0])).numpy()
                audit[mode]=dict(seed11_identical=int((s==single).sum()),ensemble_identical=int((e==pick).sum()),
                    ensemble_donor_identical=int((ed==dp).sum()),n=len(e))
                if not np.array_equal(e,pick) or not np.array_equal(s,single) or not np.array_equal(ed,dp):raise ValueError(('Singleton inference drift',mode,audit[mode]))
            arms[mode]=dict(**m,donor_changed=int((pick!=dp).sum()),donor_cost=don['cost'],real_minus_donor=paired(c,dc,tasks),
                donor_mean_absolute_logit_change=float(np.abs(score-swap).mean()),
                per_seed={str(s):metrics(r,cost,ref,tasks)[0] for s,r in zip((11,22,33),real)})
            store[f'L{level}_{mode}_scores']=np.stack(real);store[f'L{level}_{mode}_donor_scores']=np.stack(other)
            print(level,mode,arms[mode]['cost'],arms[mode]['donor_changed'],flush=True)
        comps={f'{a}_minus_{b}':paired(by_mode[a],by_mode[b],tasks) for a,b in [('geometry','frozen_geometry'),('direct','frozen_direct'),('geometry','direct'),('frozen_geometry','frozen_direct')]}
        book[str(level)]=dict(arms=arms,comparisons=comps)
    out=root/'results'
    np.savez_compressed(out/'deployment_scores.npz',name=[r['name'] for r in test],task=tasks,cost=cost,donor=donor,**store)
    atomic(out/'deployment.json',dict(n=len(ids),fixed8=float(ref.mean()),oracle=float(cost.min(1).mean()),levels=book,
        streaming_vs_independent_singleton=audit,source_model_lock=sha(root/'models/lock.json'),evaluation=sha(Path(__file__)),
        protocol='Use one native-size image convolution and one native-length recurrent prefix per score. Independent deployed scheduler verification covers both true and donor frames at full source size. Earlier batched approximation is archived separately.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');run(a.root)
