"""Fit the target-task motor controller without access to learned boundary policies."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from motor import Motor


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(cache,out):
    units=json.loads((cache/'manifest.json').read_text())['splits']['unseen']
    rng=np.random.default_rng(251225)
    grouped={k:[] for k in ('train','calibration','test')}
    for task in range(10):
        items=sorted((x for x in units if x['task']==task),key=lambda x:x['id'])
        items=[items[i] for i in rng.permutation(len(items))]
        a,b=int(.7*len(items)),int(.85*len(items))
        for name,part in zip(grouped,(items[:a],items[a:b],items[b:])):
            grouped[name].extend(part)
    receipt=dict(splits=grouped,source=sha(cache/'manifest.json'),fit_code=sha(Path(__file__)),model_code=sha(Path(__file__).with_name('motor.py')))
    path=out/'split.json';spec=json.dumps(receipt,sort_keys=True)
    if path.exists() and path.read_text()!=spec:raise ValueError('Motor training split changed')
    path.write_text(spec)
    tensors={};indices={}
    for name,items in grouped.items():
        zs=[];qs=[];acts=[];starts=[];ends=[];tasks=[];offset=0
        for item in items:
            with np.load(cache/'episodes'/item['file']) as z:
                length=len(z['a']);zs.append(z['z']);qs.append(z['q']);acts.append(z['a'])
                starts.extend([offset]*length);ends.extend([offset+length-1]*length);tasks.extend([item['task']]*length)
                offset+=length
        tensors[name]=tuple(torch.as_tensor(x,device='cuda') for x in (np.concatenate(zs).astype('float32'),np.concatenate(qs),np.concatenate(acts),np.array(starts),np.array(ends),np.array(tasks)))
    return tensors


def batch(model,data,t0,age):
    z,q,a,beg,end,task=data;device=z.device
    history=torch.maximum(t0[:,None]+torch.arange(-5,1,device=device),beg[t0,None])
    known=a[(history-1).clamp_min(0)]*(history!=beg[t0,None])[:,:,None]
    plan=model.predict(z[history],q[history],known,task[t0])
    steps=torch.minimum(t0[:,None]+torch.arange(20,device=device),end[t0,None]);t=steps[torch.arange(len(t0),device=device),age]
    prev=a[(t-1).clamp_min(0)]*(t!=beg[t])[:,None]
    pred=model.decode(plan,z[t],q[t],prev,task[t],age)
    target=(a[t]-model.a_mean)/model.a_std
    decoded=F.smooth_l1_loss(pred[:,:6],target[:,:6])+F.binary_cross_entropy_with_logits(pred[:,6],(a[t,6]>0).float())
    target_seq=(a[steps]-model.a_mean)/model.a_std
    seq=F.smooth_l1_loss(plan[0][:,:,:6],target_seq[:,:,:6])+F.binary_cross_entropy_with_logits(plan[0][:,:,6],(a[steps,6]>0).float())
    pose=F.smooth_l1_loss(plan[1],(q[steps]-model.q_mean)/model.q_std)
    return decoded+.55*seq+.25*pose,decoded,((model.native(pred)-a[t]).abs().mean(0))


def score(model,data):
    model.eval()
    # Fixed start/age pairs cover the entire split again for each checkpoint.
    losses=[];metrics=[];device=data[0].device
    rng=torch.Generator(device=device).manual_seed(6721)
    with torch.no_grad():
        for i in range(0,len(data[0]),4*192):
            t=torch.arange(i,min(i+4*192,len(data[0])),4,device=device)
            age=torch.randint(0,18,(len(t),),generator=rng,device=device)
            _,loss,mae=batch(model,data,t,age);losses.append(float(loss)*len(t));metrics.append((len(t),mae.cpu().numpy()))
    n=sum(x[0] for x in metrics)
    return dict(loss=sum(losses)/n,n=n,native_mae=(sum(k*v for k,v in metrics)/n).tolist())


def fit(cache,out):
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(11);torch.set_float32_matmul_precision('high')
    banks=data(cache,out);train=banks['train'];model=Motor().cuda()
    with torch.no_grad():
        for feat,values in [('q',train[1]),('a',train[2])]:
            getattr(model,feat+'_mean').copy_(values.mean(0));getattr(model,feat+'_std').copy_(values.std(0).clamp_min(.004))
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0005)
    tracked={};best=float('inf')
    for tick in range(1,3601):
        model.train()
        if tick==2401:
            for g in opt.param_groups:g['lr']=.0002
        t=torch.randint(len(train[0]),(160,),device='cuda');age=torch.randint(0,18,(len(t),),device='cuda')
        loss,_,_=batch(model,train,t,age);opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if tick%400==0:print('update',tick,'loss',round(float(loss),4),flush=True)
        if tick in (1800,3600):
            ck=score(model,banks['calibration']);tracked[str(tick)]=ck
            if ck['loss']<best:
                best=ck['loss'];torch.save(dict(weights=model.state_dict(),step=tick),out/'motor.pt')
    lock=dict(calibration=tracked,sha256=sha(out/'motor.pt'),split_sha256=sha(out/'split.json'))
    (out/'lock.json').write_text(json.dumps(lock,indent=2))
    model.load_state_dict(torch.load(out/'motor.pt',weights_only=True)['weights'])
    test=score(model,banks['test'])
    (out/'offline_test.json').write_text(json.dumps(test,indent=2))
    print('locked',lock,'test',test,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    fit(a.cache,a.out)
