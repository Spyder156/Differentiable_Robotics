"""Train predictive worlds on fixed visual coordinates for image-goal planning controls."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.signal import lfilter
from torch.nn import functional as F
from train import Episodes,sha,atomic,validate
from straight_model import World


def ema(bank):
    chunks=[]
    for start,n in zip(bank.starts.cpu().tolist(),bank.n.cpu().tolist()):
        v=bank.x[start:start+n].float().cpu().numpy()
        seq=lfilter([.25],[1.,-.75],v,axis=0,zi=.75*v[:1])[0]
        chunks.append(seq.astype(np.float16))
    bank.x=torch.from_numpy(np.concatenate(chunks)).to(bank.device)


def run(root,base):
    out=root/'fixed_world';out.mkdir(exist_ok=True);models=out/'models';models.mkdir(exist_ok=True)
    design=json.loads((base/'design.json').read_text())['splits'];lock=out/'protocol.json'
    plan=dict(training=sha(base/'design.json'),source=['raw','inertia','ema'],origin='Frozen-camera world-planning controls. Only the action-aware dynamics predictor is updated. Fixed coordinates shared by source and target.',steps=6000,seeds=[11,22,33],code=sha(Path(__file__)))
    if lock.exists():assert json.loads(lock.read_text())==plan
    else:atomic(lock,plan)
    for view in plan['source']:
        source='inertia' if view=='inertia' else 'raw'
        train=Episodes(base,design['train'],source);val=Episodes(base,design['validation'],source)
        if view=='ema':ema(train);ema(val)
        sd=(train.a.mean(0),train.a.std(0).clamp_min(.001))
        for seed in plan['seeds']:
            tag=f'{view}_{seed}';ck=models/(tag+'.pt');r=models/(tag+'.json')
            if r.exists():assert sha(ck)==json.loads(r.read_text())['sha256'];continue
            torch.manual_seed(seed);net=World(False).cuda();net.encoder=torch.nn.Identity();opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.002);gen=torch.Generator(device='cuda').manual_seed(seed+701)
            t0=time.monotonic();metrics=[]
            for k in range(1,6001):
                x,a=train.batch(gen,32,sd);y=net.predict(x,a);loss=F.mse_loss(y,x[:,4:])
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                if k in [100,3000,6000]:metrics.append(dict(step=k,validation=validate(net,val,sd)))
            tmp=ck.with_suffix('.part');torch.save(dict(world=net.state_dict(),fixed=view,large=False,action_norm=sd,seed=seed,protocol=sha(lock)),tmp);tmp.replace(ck)
            atomic(r,dict(sha256=sha(ck),history=metrics,seconds=time.monotonic()-t0));print(tag,'complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);args=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(args.root,args.base)

