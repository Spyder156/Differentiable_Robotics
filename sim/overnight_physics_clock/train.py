"""Fit ordered motor trajectories and action-conditioned physical forecasts before learning timing."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dataset import partition,read_ref,source_demos,fit_scales,future,window,forks
from mixer import Mixer,MODES,HORIZONS,V

def tensor(x):return torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.float32)
def packed(samples):
    return tuple(tensor(np.stack(v)) for v in zip(*samples))
def atomic(path,obj):
    tmp=path.with_suffix('.part');torch.save(obj,tmp);tmp.replace(path)
def document(path,obj):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def pool_demo(refs,batch,rng,stats):
    pairs=[];targets=[];rates=[]
    for _ in range(batch):
        ref=refs[rng.integers(len(refs))]
        t=int(rng.integers(1,len(ref['action'])-1))
        pairs.append(window(ref,t,stats))
        targets.append(future(ref['z'][t:t+17],ref['q'][t:t+17],ref['action'][t:t+16],stats))
        rates.append(ref['rate'])
    return packed(pairs),packed(targets),tensor(rates)

def motion_loss(net,h,z,actions,targets,hmask,rate):
    seconds=tensor(HORIZONS)[None]/rate[:,None]
    pred=net.forecast(h,z,actions,seconds,[k-1 for k in HORIZONS])
    err=F.smooth_l1_loss(pred,targets,reduction='none')
    term=(err[:,:,:V].mean(-1)+err[:,:,V:].mean(-1))/2
    return (term*hmask).sum()/hmask.sum().clamp_min(1)

def action_loss(pred,target,mask):
    err=F.smooth_l1_loss(pred,target,reduction='none').mean(-1)
    return (err*mask).sum()/mask.sum().clamp_min(1)

def stepper(net,lr):
    return torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.015)
def update(loss,opt,net):
    opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
def pretrain(root,refs,stats,seed,name,a):
    rep='retrieval_turn' if name.startswith('retrieval') else ('causal_turn' if name.startswith('causal') else 'prefix_turn')
    # Predictive/direct and geometric heads start from the very same pretrained trunk.
    dest=root/'models'/f'init_{rep}_s{seed}.pt'
    if dest.is_file():return torch.load(dest,weights_only=True,map_location='cpu')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Mixer(rep).cuda()
    opt=stepper(net,.00045)
    for i in range(a.pretrain):
        x,(act,tr,hmask,mask),rate=pool_demo(refs,a.batch,rng,stats)
        h,z,_=net.encode(*x);h=h[:,-1];z=z[:,-1]
        ordered=net.sequence(h).reshape(-1,2,10,7)
        loss=action_loss(ordered.mean(1),act[:,:10],mask)+.55*motion_loss(net,h,z,act,tr,hmask,rate)
        update(loss,opt,net)
        if (i+1)%300==0:print(rep,seed,'pretrain',i+1,float(loss.detach()),flush=True)
    state={k:v.detach().cpu() for k,v in net.state_dict().items()}
    atomic(dest,state);return state

def collate(rows):
    return (packed([r['inputs'] for r in rows]),packed([r['target'] for r in rows]),
            tensor([r['rate'] for r in rows]),tensor([r['diff'] for r in rows]))
def minibatch(data,ix):
    x,target,rate,y=data
    return tuple(a[ix] for a in x),tuple(a[ix] for a in target),rate[ix],y[ix]

@torch.no_grad()
def evaluate(net,data):
    net.eval();x,target,rate,y=data
    sets=[net(*(v[i:i+16] for v in x)) for i in range(0,len(y),16)]
    score=torch.cat([k[0] for k in sets]);turn=torch.cat([k[1] for k in sets])
    ordered=torch.cat([k[2] for k in sets]);h=torch.cat([k[3] for k in sets]);z=torch.cat([k[4] for k in sets])
    a,dz,mh,ma=target
    ml=motion_loss(net,h,z,a[:,0],dz[:,0],mh[:,0],rate)
    al=action_loss(ordered,a[:,:,:10],ma)
    return score.cpu().numpy(),dict(ordered=float(al),forecast=float(ml),turn_mean=float(turn.mean()),turn_std=float(turn.std()))

def train_one(root,name,seed,init,data,val,y_np,yscale,a,groups,model_factory=Mixer):
    file=root/'models'/f'{name}_s{seed}.pt'
    if file.exists():return
    torch.manual_seed(seed);net=model_factory(name).cuda()
    net.load_state_dict(init);net.arc_radius.fill_(a.radius);rng=np.random.default_rng(seed)
    opt=stepper(net,.00018);best=None;table=[]
    shuffled=np.arange(len(y_np))
    if name=='prefix_shuffle':
        control_rng=np.random.default_rng(seed+909)
        for key in np.unique(groups):
            ids=np.flatnonzero(groups==key)
            if len(ids)>1:shuffled[ids]=np.roll(ids,control_rng.integers(1,len(ids)))
    for i in range(a.steps):
        ix=rng.integers(len(y_np),size=a.batch)
        x,(act,tr,mh,ma),rate,y=minibatch(data,ix)
        net.train();score,_,ordered,h,z=net(*x)
        if name=='prefix_shuffle':y=data[-1][shuffled[ix]]
        scaled=(y/yscale).clamp(-4.,4.)
        # Native utility differences carry signed supervision, including ties at zero.
        loss=F.smooth_l1_loss(score,scaled)+.30*action_loss(ordered,act[:,:,:10],ma)
        if net.cfg.dynamics:
            which=(i%2)
            loss=loss+.55*motion_loss(net,h,z,act[:,which],tr[:,which],mh[:,which],rate)
        update(loss,opt,net)
        if (i+1)%40==0 or i+1==a.steps:
            s,_=evaluate(net,data);v,metrics=evaluate(net,val);target=val[-1].cpu().numpy()
            # Threshold is a training score quantile, selection sees only validation continuations.
            for q in (.25,.50,.75):
                th=float(np.quantile(s,q));choice=v>th
                gain=float(np.mean(choice*target));metrics2=dict(metrics,updates=i+1,quantile=q,threshold=th,
                    validation_gain=gain,fraction_early=float(np.mean(choice)))
                table.append(metrics2)
                # Break utility ties using validation ordered actions, then central quantile.
                key=(gain,-metrics['ordered'],-abs(q-.5))
                if best is None or key>best[0]:
                    best=(key,metrics2,{k:p.detach().cpu().clone() for k,p in net.state_dict().items()})
    document(file.with_suffix('.json'),dict(name=name,seed=seed,chosen=best[1],selection=table))
    atomic(file,dict(state=best[2],threshold=best[1]['threshold'],name=name,seed=seed))
    print('fit',name,seed,best[1],flush=True)

def main(a):
    root=a.root;torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    (root/'models').mkdir(exist_ok=True)
    cases=partition(root)
    refs={c['id']:read_ref(root/'reference'/(c['id']+'.npz')) for s in ['train','val'] for c in cases[s]}
    train_refs=[refs[c['id']] for c in cases['train']]
    stats=fit_scales(train_refs)
    speed=np.concatenate([np.sqrt(np.mean((np.diff(r['z'].astype('f'),axis=0)/stats['zsd'])**2,axis=1)) for r in train_refs])
    a.radius=3*float(np.median(speed[speed>1.e-6]))
    out=root/'models'/'statistics.npz'
    if not out.exists():np.savez(out,**stats)
    else:
        with np.load(out) as d:
            for k in stats:assert np.array_equal(d[k],stats[k])
    demos=source_demos(root,cases['train'],a.demo_hz)
    rows={s:forks(root,refs,cases[s],stats) for s in ['train','val']}
    document(root/'source_credit.json',dict(pretraining_demonstrations=len(demos),
        demonstration_tasks=sorted({int(d['task']) for d in demos}),source_cases=len(train_refs),
        demo_hz=demos[0]['rate'],demo_clock='Held plan input repeats the last applied demonstration action.',
        pairs={s:[dict(case=r['case'],tick=r['t'],delta=r['diff'],terminal_delta=r['terminal']) for r in rows[s]] for s in rows}))
    data,val=[collate(rows[s]) for s in ['train','val']]
    yn=data[-1].cpu().numpy();scale=max(.05,float(np.sqrt(np.mean(yn**2))))
    for seed in (11,22,33):
        for mode in MODES:
            init=pretrain(root,demos+train_refs,stats,seed,mode,a)
            train_one(root,mode,seed,init,data,val,yn,scale,a,np.asarray([r['case'] for r in rows['train']]))
    paths=[root/'models'/f'{k}_s{s}.pt' for k in MODES for s in (11,22,33)]
    document(root/'fit.lock.json',dict(seeds=[11,22,33],modes=list(MODES),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[out]},args={k:v for k,v in vars(a).items() if k!='root'}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--batch',type=int,default=24)
    p.add_argument('--demo-hz',type=float,help='Override recorded rate to reproduce the original nominal-time run.');p.add_argument('--pretrain',type=int,default=900);p.add_argument('--steps',type=int,default=240);main(p.parse_args())
