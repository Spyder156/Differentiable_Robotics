"""Fit continuous closed-loop feedback and residual neural action from successful demonstrations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from motor_policy import goal_features,residual_features,make_controller


def load(directory):
    demos=defaultdict(list)
    for path in sorted(directory.glob('*.npz')):
        with np.load(path) as z:
            if int(z['success']):demos[int(z['replan'])].append({k:z[k].copy() for k in z.files})
    if min(len(demos[k]) for k in (0,1))<4:raise ValueError('Need at least four successful demonstrations of each branch')
    return demos


def fit_gain(groups):
    samples=[[],[],[]]
    for demos in groups.values():
        for d in demos:
            a=d['action'][:,:3];p=d['q'][:,:3];dq=np.diff(p,axis=0);da=np.diff(a,axis=0)
            mask=(abs(a[:-1])<.98)&(abs(a[1:])<.98)&(abs(dq)>.0002)
            for axis in range(3):
                m=mask[:,axis];samples[axis].extend((-da[m,axis]/dq[m,axis]).tolist())
    gains=np.array([np.median(s) for s in samples])
    if np.any(gains<=0) or not np.isfinite(gains).all():raise ValueError('Feedback gain not identifiable from action trajectories')
    return gains


def boundaries(demos,gain):
    q=np.stack([d['q'][:,:3] for d in demos]);a=np.stack([d['action'] for d in demos]);n=a.shape[1]
    # Under a fixed target, measured motion predicts the next command. Detect
    # consistent jumps in that prediction and changes in orientation/grasp command.
    pred=np.clip(a[:,:-1,:3]-np.diff(q,axis=1)*gain,-1,1)
    innovation=np.maximum(abs(a[:,1:,:3]-pred).max(-1),abs(np.diff(a[:,:,3:],axis=1)).max(-1))
    strength=np.quantile(innovation,.8,axis=0)
    indices=np.flatnonzero(strength>.22)
    # A clipped motor command can briefly hide a target switch; choose the peak
    # among adjacent innovations, using only the expert actions to identify modes.
    peaks=[]
    for region in np.split(indices,np.where(np.diff(indices)>2)[0]+1):
        if len(region):peaks.append(1+int(region[np.argmax(strength[region])]))
    return np.array([*peaks,n],dtype=int)


def affine_fit(X,Y):
    x=np.asarray(X);y=np.asarray(Y);scale=np.maximum(x.std(0),.015);scale[0]=1
    mean=x.mean(0);mean[0]=0;xn=(x-mean)/scale
    w=np.linalg.solve(xn.T@xn+np.eye(x.shape[1])*.02,xn.T@y)/scale
    w[0]-=mean@w
    return w


def fit(demos,output):
    gain=fit_gain(demos);weights={'gain':gain};segments=[]
    for branch,group in sorted(demos.items()):
        ends=boundaries(group,gain);weights[f'cuts{branch}']=ends
        for phase,end in enumerate(ends):
            lo=int(ends[phase-1]) if phase else 0;key=f'{branch}_{phase}';Xs=[];ys=[]
            for d in group:
                q=d['q'][lo:end];a=d['action'][lo:end];dec=d['decision_q'];start=q[0,:3]
                Xs.append(goal_features(dec,d['plate'],d['target_xy'],start))
                tp=q[:,:3]+a[:,:3]/gain
                # Saturated axes give intervals, so regress from samples with
                # unclipped feedback on each axis, using the nearest tail if necessary.
                vals=[]
                for axis in range(3):
                    mask=abs(a[:,axis])<.985
                    vals.append(np.median(tp[mask,axis]) if mask.any() else tp[-1,axis])
                ys.append(np.array(vals)-dec[:3])
            weights['goal'+key]=np.stack([affine_fit(Xs,np.array(ys)[:,j]) for j in range(3)],axis=1)
            weights['other'+key]=np.median(np.concatenate([d['action'][lo:end,3:] for d in group]),axis=0)
            segments.append((branch,phase,lo,int(end)))
    xs=[];ys=[];base=[]
    for i,(br,phase,lo,end) in enumerate(segments):
        key=f'{br}_{phase}';code=np.eye(len(segments))[i];weights['embedding'+key]=code
        for d in demos[br]:
            start=d['q'][lo,:3];dec=d['decision_q'];context=goal_features(dec,d['plate'],d['target_xy'],start)
            ref=dec[:3]+context@weights['goal'+key]
            for t in range(lo,end):
                q=d['q'][t];cmd=np.r_[np.clip(gain*(ref-q[:3]),-1,1),weights['other'+key]]
                xs.append(np.r_[residual_features(q,d['prev'][t],cmd,ref,start,t-lo,end-lo),code]);base.append(cmd);ys.append(d['action'][t])
    X=np.stack(xs);mu=X.mean(0);sd=np.maximum(X.std(0),.04);weights.update(mean=mu,std=sd)
    X=torch.as_tensor(np.clip((X-mu)/sd,-5,5),device='cuda',dtype=torch.float32)
    y=torch.as_tensor(np.stack(ys),device='cuda',dtype=torch.float32);u=torch.as_tensor(np.stack(base),device='cuda',dtype=torch.float32)
    torch.manual_seed(147);net=nn.Sequential(nn.Linear(X.shape[1],64),nn.Tanh(),nn.Linear(64,7),nn.Tanh()).cuda()
    nn.init.zeros_(net[2].weight);nn.init.zeros_(net[2].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    for _ in range(1000):
        idx=torch.randint(len(X),(512,),device='cuda');r=.1*net(X[idx]);pred=(u[idx]+r).clamp(-1,1)
        loss=(pred-y[idx]).square().mean()+.015*r.square().mean();opt.zero_grad();loss.backward();opt.step()
    for i,j in [(0,1),(2,2)]:
        weights[f'layer{j}']=net[i].weight.detach().cpu().numpy().T;weights[f'bias{j}']=net[i].bias.detach().cpu().numpy()
    for name,scale in [('neural',1),('affine',0)]:
        weights['residual_scale']=np.array(scale)
        target=output/f'{name}.npz';tmp=target.with_suffix('.part')
        with tmp.open('wb') as f:np.savez(f,**weights)
        tmp.replace(target)
    print('motor fit',len(X),'observed commands; gain',gain,'phase boundaries',weights['cuts0'],weights['cuts1'],flush=True)


def validate(model,group):
    actor=make_controller(model);result={}
    for br,demos in group.items():
        errors=[]
        for d in demos:
            actor.reset(d['decision_q'],d['plate'],d['target_xy'],br)
            predicted=np.stack([actor.step(q,p,t) for t,(q,p) in enumerate(zip(d['q'],d['prev']))]);errors.append(abs(predicted-d['action']))
        e=np.concatenate(errors);result[br]=dict(count=len(e),mae_xyz=float(e[:,:3].mean()),p99_xyz=float(np.percentile(e[:,:3],99)),grip_sign_error=float((e[:,-1]>1).mean()))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();out=args.root/'models';out.mkdir(exist_ok=True,parents=True)
    fit(load(args.root/'demos/train'),out);val=load(args.root/'demos/validation')
    stats={n:validate(out/f'{n}.npz',val) for n in ['neural','affine']}
    (out/'validation_imitation.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats),flush=True)
