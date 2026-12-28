"""Learn whether a geometric turn justifies interrupting now, given that waiting is possible."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from model import Gate, STAGES, norm

MODES=('never_raw_geometry','wait_raw_geometry','wait_ema_geometry','wait_adaptive_geometry','wait_raw_direct','wait_adaptive_direct')
SEEDS=(11,22,33)


def array_digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def fit_wait_targets(x, pay, groups):
    """Out-of-fold returns from viable waiting policies. Later test images never enter a score."""
    out=np.zeros((len(x),4),dtype=np.float32)
    outcome=np.zeros((len(x),4),dtype=np.int64)
    # Three recent observations, with separate scaling for vision and robot state.
    def pairwise(ref,query):
        r2=np.sum(ref**2,1)
        return np.maximum(0,np.sum(query**2,1)[:,None]+r2[None,:]-2*query@ref.T)
    for fold in range(5):
        train=np.flatnonzero(groups%5!=fold);hold=np.flatnonzero(groups%5==fold)
        mu=x[train].mean((0,1));scale=x[train].std((0,1)).clip(.015)
        a=np.clip((x-mu)/scale,-8,8)
        fut_train=pay[train,4].copy()
        fut_hold=pay[hold,4].copy()
        choice_hold=np.full(len(hold),4)
        for j in (2,1,0):
            t=STAGES[j]
            out[hold,j]=pay[hold,j+1]-fut_hold
            outcome[hold,j]=choice_hold
            state=np.concatenate([a[:,t],a[:,t]-a[:,t-2],a[:,t-2]-a[:,t-4]],-1)
            state=state.reshape(len(a),3,559)
            state[:,:,:544]/=np.sqrt(544);state[:,:,544:552]/=np.sqrt(8);state[:,:,552:]/=np.sqrt(7)
            state=state.reshape(len(a),-1).astype('float64')
            train_dist=pairwise(state[train],state[train])
            bandwidth=max(float(np.median(train_dist)),1e-6)
            K=np.exp(-train_dist/bandwidth)
            y=pay[train,j+1]-fut_train
            bias=y.mean()
            coef=np.linalg.solve(K+.5*np.eye(len(train)), y-bias)
            stop_train=K@coef+bias>0
            stop_hold=np.exp(-pairwise(state[train],state[hold])/bandwidth)@coef+bias>0
            fut_train=np.where(stop_train,pay[train,j+1],fut_train)
            fut_hold=np.where(stop_hold,pay[hold,j+1],fut_hold)
            choice_hold=np.where(stop_hold,j+1,choice_hold)
    # All funded decisions must use their ticket at the last opportunity.
    return out[:,:3].copy(),outcome[:,:3].copy()


class Reader(nn.Module):
    def __init__(self,mode):
        super().__init__()
        _,self.filter,head=mode.split('_')
        self.gate=Gate('direct' if head=='direct' else 'full_tangent')
        if self.filter=='adaptive':
            self.reliability=nn.Sequential(nn.Linear(32+15,32),nn.GELU(),nn.Linear(32,32))
            nn.init.zeros_(self.reliability[-1].weight)
            nn.init.constant_(self.reliability[-1].bias,-2)
        t=torch.arange(39)
        lag=t[:,None]-t[None,:]
        weight=torch.where(lag>=0,.25*.75**lag.clamp_min(0),0.)
        weight[:,0]=.75**t
        self.register_buffer('weight',weight)

    def filter_camera(self,x):
        if self.filter=='raw':return x
        vision=x[:,:,:544]; state=x[:,:,544:]
        slow=self.weight@vision
        if self.filter=='adaptive':
            residual=(vision-slow).reshape(*vision.shape[:2],17,32)
            current=state.unsqueeze(-2).expand(-1,-1,17,-1)
            gain=torch.sigmoid(self.reliability(torch.cat((residual,current),dim=-1)))
            slow=slow+(gain*residual).flatten(-2)
        return torch.cat((slow,state),dim=-1)

    def forward(self,x):
        return self.gate(self.filter_camera(x))[:,:3]


def fit(root):
    torch.set_num_threads(2)
    with np.load(root/'train.npz') as f:
        a=f['x'].astype('float32');y=f['r'].astype('float32');groups=f['groups']
    wait,suffix=fit_wait_targets(a,y,groups)
    target={'wait':torch.from_numpy(wait),'never':torch.from_numpy(y[:,1:4]-y[:,:1])}
    x=torch.from_numpy(a)
    mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.015);x=norm(x,mu,sd)
    dest=root/'fit';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'targets.npz',wait=wait,source_suffix_choice=suffix,groups=groups)
    info={'source_retry_by_tick':y.sum(0).tolist(),'source_timing_sensitive':int(np.ptp(y[:,1:],axis=1).sum()),'sha_train':hashlib.sha256((root/'train.npz').read_bytes()).hexdigest(),'targets':array_digest(wait),'models':{}}
    for mode in MODES:
        for seed in SEEDS:
            file=dest/f'{mode}_{seed}.pt';torch.manual_seed(seed)
            model=Reader(mode);optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            batches=torch.Generator().manual_seed(seed+739)
            yy=target[mode.split('_')[0]]
            for step in range(400):
                idx=torch.randint(len(x),(24,),generator=batches)
                pred=model(x[idx]);loss=(pred-yy[idx]).square().mean()
                optim.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optim.step()
            model.eval()
            with torch.no_grad():
                orig=model(x[:4]);leak=[]
                for j,t in enumerate(STAGES[:3]):
                    alt=x[:4].clone();alt[:,t+1:]+=2*torch.randn_like(alt[:,t+1:])
                    leak.append(float((model(alt)[:,:j+1]-orig[:,:j+1]).abs().max()))
                assert max(leak)<2e-6
            torch.save(dict(state=model.state_dict(),mu=mu,sd=sd),file)
            info['models'][file.stem]=dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),max_future_effect=max(leak),parameters=sum(p.numel() for p in model.parameters()))
            print(file.stem,flush=True)
    (dest/'fit.json').write_text(json.dumps(info,indent=2))


@torch.inference_mode()
def decide(root,features):
    torch.set_num_threads(2)
    x0=np.load(features)
    x=torch.from_numpy(x0['x'].astype('float32'));fit=root/'fit'
    scores={}
    lock=json.loads((fit/'fit.json').read_text())
    for mode in MODES:
        per=[]
        for seed in SEEDS:
            name=f'{mode}_{seed}';p=fit/(name+'.pt')
            assert hashlib.sha256(p.read_bytes()).hexdigest()==lock['models'][name]['sha256']
            ck=torch.load(p,map_location='cpu',weights_only=True)
            model=Reader(mode).eval();model.load_state_dict(ck['state'])
            value=torch.cat([model(norm(v,ck['mu'],ck['sd'])) for v in x.split(32)]).numpy()
            per.append(value);scores[name]=value
        scores[mode+'_ensemble']=np.mean(per,axis=0)
    np.savez_compressed(root/(features.stem+'_choices.npz'),ids=x0['ids'],**scores)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','decide']);p.add_argument('root',type=Path);p.add_argument('features',type=Path,nargs='?')
    args=p.parse_args()
    if args.mode=='fit':fit(args.root)
    else:decide(args.root,args.features)
