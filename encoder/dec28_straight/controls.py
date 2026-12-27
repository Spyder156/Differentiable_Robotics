"""Camera-free and constant controls for the two independent linear-readout tasks."""
import argparse,json
from pathlib import Path
import numpy as np
from train import atomic,sha


def identity(root):
    meta=json.loads((root/'sem_data/manifest.json').read_text());result={}
    for mode in ['robot state','previous command','state and command','constant']:
        part={}
        for split,rows in meta.items():
            features=[];labels=[];keys=[]
            for r in rows:
                with np.load(root/'sem_data'/r['path']) as f:
                    q=f['proprio'];a=f['prev_action'];x=q if mode=='robot state' else a if mode=='previous command' else np.c_[q,a]
                    feat=np.r_[x[-1],x[-1]-x[23],x[-1]-x[0]].astype('float64')
                    if mode=='constant':feat=feat*0
                features.append(feat);labels.append(r['label']);keys.append(r['group'])
            part[split]=(np.asarray(features),np.asarray(labels),np.asarray(keys))
        x,y,_=part['train'];v,vy,_=part['validation'];t,ty,group=part['test'];mu=x.mean(0);x=x-mu;s=np.sum(x*x,1).mean().clip(1e-8);fits=[]
        for alpha in [.001,.01,.1,1]:
            w=x.T@np.linalg.solve(x@x.T/s+alpha*np.eye(len(x)),np.where(y==1,-1.,1.))/s
            fits.append((float(np.mean(np.where((v-mu)@w>0,2,1)==vy)),w))
        choice=int(np.argmax([f[0] for f in fits]));pred=np.where((t-mu)@fits[choice][1]>0,2,1)
        good=ty>0;means=[float((pred[(group==g)&good]==ty[(group==g)&good]).mean()) for g in np.unique(group)]
        result[mode]=dict(alpha=[.001,.01,.1,1][choice],validation=[z[0] for z in fits],conditional_id=float((pred[good]==ty[good]).mean()),eligible=int(good.sum()),empty=int((~good).sum()),group_means=means,total=int(len(ty)))
    return result


def motor(data):
    splits=json.loads((data/'design.json').read_text())['splits'];result={};parts={}
    for split,rows in splits.items():
        x=[];y=[];tasks=[]
        for r in rows:
            with np.load(data/'episodes'/r['file']) as f:
                q=f['q'];a=f['a'];ids=np.arange(1,len(q)-4,4)
                x.append(np.c_[q[ids],q[ids]-q[ids-1],a[ids-1]]);y.append(a[ids]);tasks.extend([r['task']]*len(ids))
        parts[split]=np.concatenate(x),np.concatenate(y),np.array(tasks)
    x,y,_=parts['train'];mean=y.mean(0);val,vy,_=parts['validation'];test,ty,task=parts['unseen']
    for label in ['source action mean','zero command','previous command','current robot state','robot state and measured velocity','state, velocity and previous command']:
        if label=='source action mean':pred=np.broadcast_to(mean,ty.shape);history=None
        elif label=='zero command':pred=np.zeros_like(ty);history=None
        elif label=='previous command':pred=test[:,-7:];history=None
        else:
            d={'current robot state':8,'robot state and measured velocity':16,'state, velocity and previous command':23}[label]
            xx=x[:,:d].astype('float64');mx=xx.mean(0);sx=xx.std(0).clip(.0001);x0=(xx-mx)/sx;cov=x0.T@x0/len(x0);xy=x0.T@(y-mean)/len(y)
            alphas=[.0001,.001,.01,.1];fits=[]
            for aa in alphas:
                w=np.linalg.solve(cov+aa*np.eye(d),xy);vp=(val[:,:d]-mx)/sx@w+mean;fits.append((np.abs(vp-vy).mean(),w))
            i=int(np.argmin([f[0] for f in fits]));pred=(test[:,:d]-mx)/sx@fits[i][1]+mean;history=dict(alpha=alphas[i],source_validation=[float(f[0]) for f in fits])
        e=np.abs(pred-ty).mean(1);ut=np.unique(task);vm=np.array([e[task==g].mean() for g in ut]);result[label]=dict(tasks=ut.tolist(),task_means=vm.tolist(),macro=float(vm.mean()),calibration=history)
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('base',type=Path);arg=a.parse_args()
    atomic(arg.root/'nonvisual_controls.json',dict(note='Independent controls added after initial readouts to audit information content. All train/validation/test grouping and ticks fixed as in primary.',identity=identity(arg.root),motor=motor(arg.base),source=sha(Path(__file__))))

