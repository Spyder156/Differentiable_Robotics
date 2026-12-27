"""Matched task-held-out forecasts with open-loop command and memory controls."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.signal import lfilter
from straight_model import World
from transport import TransportWorld
from train import atomic,sha


def windows(data,view):
    idx=json.loads((data/'design.json').read_text())['splits']['unseen'];rows=[];xs=[];actions=[];stride_tag=[]
    for r in idx:
        with np.load(data/'episodes'/r['file']) as f:
            x=f['inertia' if view=='inertia' else 'raw'].astype('float32');cmd=f['a']
            if view=='ema':x=lfilter([.25],[1.,-.75],x,axis=0,zi=.75*x[:1])[0].astype('float32')
        rng=np.random.default_rng(805700+r['id'])
        for stride in (1,4):
            for s in np.round(np.linspace(0,len(x)-6*stride-1,6)).astype(int):
                t=s+stride*np.arange(7);xs.append(x[t]);cmds=np.zeros((6,4,7),'float32')
                for k in range(6):cmds[k,:stride]=cmd[t[k]:t[k]+stride]
                rows.append([r['task'],r['id'],int(s)]);actions.append(cmds);stride_tag.append(stride)
    return map(np.asarray,(rows,xs,actions,stride_tag))


def run(root,data,name,checkpoint):
    out=root/'world_audit';out.mkdir(exist_ok=True);dest=out/(name+'.json')
    if dest.exists():return
    ck=torch.load(checkpoint,map_location='cuda',weights_only=True);view=ck.get('fixed','raw')
    if ck.get('adapt',False):raise ValueError('Adapted pixel continuations require full image tail; use pixel_holdout.py')
    if 'transport' in ck:net=TransportWorld(ck['transport'])
    else:net=World(ck['large'])
    if 'fixed' in ck:net.encoder=torch.nn.Identity()
    net.cuda().eval();net.load_state_dict(ck['world'])
    m,sd=ck['action_norm'];rows,x,a,stride=windows(data,view)
    indices=np.arange(len(rows));rng=np.random.default_rng(847311);alt=np.empty((8,len(rows)),dtype=int)
    for j in range(8):
        for st in (1,4):
            ix=indices[stride==st];alt[j,ix]=rng.permutation(ix)
    x=torch.as_tensor(x,device='cuda');a=torch.as_tensor(a,device='cuda');s=torch.as_tensor(stride,device='cuda')
    valid=torch.arange(4,device='cuda')[None,:]<s[:,None]
    a=((a-m)/sd)*valid[:,None,:,None]
    a=torch.cat([a.flatten(2),s[:,None,None].expand(-1,6,1)/4],-1)
    vals=[]
    with torch.inference_mode():
        for ii in np.array_split(indices,(len(indices)+63)//64):
            z=net.encoder(x[ii]);pred=net.predict(z,a[ii]);target=z[:,4:];hold=z[:,3:4]
            native=x[ii,4:,1:];dist=(native-x[ii,3:4,1:]).square().mean(-1)
            moving=dist>=torch.quantile(dist,.75,-1,keepdim=True)
            def region(p):
                delta=(p[:,:,1:,:32]-native).square().mean(-1)
                return (delta*moving).sum((1,2))/moving.sum((1,2))
            forecast=(pred-target).square().mean((2,3));base=(hold-target).square().mean((2,3))
            shifts=[]
            for wrong in alt[:,ii]:
                aa=a[ii].clone();aa[:,3:]=a[wrong,3:];y=net.predict(z,aa);shifts.append((y[:,-1]-target[:,-1]).square().mean((1,2)))
            wrong=torch.stack(shifts,1)
            rank=1.+(wrong<forecast[:,2:3]).sum(1)+.5*(wrong==forecast[:,2:3]).sum(1)
            vals.append(torch.cat([forecast,base,wrong.mean(1,keepdim=True),rank[:,None],(rank==1).float()[:,None],region(pred)[:,None],region(hold)[:,None]],1).cpu().numpy())
    vals=np.concatenate(vals);u=np.unique(rows[:,0]);results={}
    for st in [1,4]:
        task=np.stack([vals[(rows[:,0]==g)&(stride==st)].mean(0) for g in u]);ratio=task[:,:3]/np.maximum(task[:,3:6],1e-10)
        task=np.c_[task,ratio];rng=np.random.default_rng(87111);boot=task[rng.integers(len(u),size=(10000,len(u)))].mean(1)
        results[str(st)]=dict(tasks=u.tolist(),task_means=task.tolist(),macro=task.mean(0).tolist(),ci=np.percentile(boot,[2.5,97.5],axis=0).tolist())
    atomic(dest,dict(checkpoint=sha(checkpoint),manifest=sha(data/'design.json'),sequence_count=len(rows),episodes=len(set(rows[:,1])),columns=['latent_mse1','latent_mse2','latent_mse3','hold1','hold2','hold3','wrong_command_mse3','correct_action_rank_among9','rank1','salient_region_teacher_mse','salient_region_hold_mse','mse1_over_hold','mse2_over_hold','mse3_over_hold'],results=results))
    print(name,results['4']['macro'][-3:],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('name');p.add_argument('checkpoint',type=Path);a=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.root,a.base,a.name,a.checkpoint)

