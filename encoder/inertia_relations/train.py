"""Learn a stable per-frame visual embedding with and without relational distillation."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import FrameEncoder
from prepare import DATA,protocol


def read_raw(path):
    with np.load(path) as f:
        a=f['actions'].astype('float32');q=f['state'].astype('float32');x=np.concatenate([f['cls'],f['grid'].reshape(len(a),-1)],axis=1).astype('float16')
    return torch.from_numpy(x),q,a


def fit_projection(data):
    moments={s:[0,torch.zeros(768,device='cuda',dtype=torch.float64),torch.zeros(768,768,device='cuda',dtype=torch.float64)] for s in ('cls','patch')}
    for r in data:
        x=r['x'][np.linspace(0,len(r['x'])-1,8,dtype=int)].cuda().float().reshape(-1,17,768)
        for key,arr in [('cls',x[:,0]),('patch',x[:,1:].reshape(-1,768))]:
            n,mu,gram=moments[key];moments[key][0]=n+len(arr);mu+=arr.sum(0).double();gram+=(arr.T@arr).double()
    proj={}
    for key,dim in [('cls',256),('patch',128)]:
        n,total,gram=moments[key];mu=total/n;cov=gram/n-mu[:,None]*mu[None];ev,V=torch.linalg.eigh(cov.cpu());eig=ev[-dim:].flip(0).clamp_min(1e-6)
        proj[key+'_mean']=mu.float().cpu();proj[key+'_basis']=V[:,-dim:].flip(1).float().contiguous();proj[key+'_scale']=eig.mean().sqrt().float()
    return proj


@torch.inference_mode()
def teacher(model,r):
    x=model.anchor(r['x'].cuda());q=torch.tensor(r['q'],device='cuda');a=torch.tensor(r['a'],device='cuda');n=len(x)
    t=torch.arange(n,device='cuda');dt=torch.arange(-4,5,device='cuda');idx=t[:,None]+dt[None];valid=(idx>=0)&(idx<n);idx=idx.clamp(0,n-1)
    v=q[:,3:6];angle=v.norm(dim=-1,keepdim=True);quat=torch.cat((torch.cos(angle/2),v/angle.clamp_min(1.e-6)*torch.sin(angle/2)),-1)
    rot=2*torch.acos((quat[idx]*quat[:,None]).sum(-1).abs().clamp(max=1));pos=(q[idx,:3]-q[:,None,:3]).norm(dim=-1);jaw=q[:,6]-q[:,7];jaw=(jaw[idx]-jaw[:,None]).abs()
    dist=(pos/.014).square()+(rot/.12).square()+(jaw/.006).square()+(dt/2.7).square()[None]
    weights=torch.exp(-.5*dist)*valid*((a[idx,6]>0)==(a[:,6,None]>0));target=(weights[:,:,None]*x[idx]).sum(1)/weights.sum(1,keepdim=True).clamp_min(.1)
    acceleration=torch.zeros(n,device='cuda');acceleration[1:-1]=(q[2:,:3]+q[:-2,:3]-2*q[1:-1,:3]).norm(dim=-1)
    steady=torch.exp(-acceleration/.004);steady[1:-1]*=((a[2:,6]>0)==(a[:-2,6]>0)).float()
    return target.half().cpu(),steady.cpu()


def gram_loss(z,reference):
    z=z-z.mean(1,keepdim=True);reference=reference-reference.mean(1,keepdim=True)
    K=z@z.transpose(1,2)/z.shape[-1];G=reference@reference.transpose(1,2)/z.shape[-1];eps=1.e-6
    shape=(1-F.cosine_similarity(K.flatten(1),G.flatten(1),dim=1,eps=eps)).mean()
    volume=(torch.log(K.diagonal(dim1=1,dim2=2).mean(-1)+eps)-torch.log(G.diagonal(dim1=1,dim2=2).mean(-1)+eps)).square().clamp(max=4).mean()
    return shape+.12*volume


def sample(data,rng):
    ii=rng.integers(len(data),size=10);raw=[];target=[];smooth=[];jitter=[];clean=[];jtarget=[]
    for i in ii:
        r=data[i];n=len(r['x']);start=rng.integers(n-11);wide=np.sort(rng.choice(n,8,replace=False));t=np.r_[np.arange(start,start+12),wide];j=int(rng.integers(6));raw.append(r['x'][t]);target.append(r['target'][t]);smooth.append(r['steady'][start:start+12]);jitter.append(r['jitter'][j]);clean.append(r['clean'][j]);jtarget.append(r['target'][r['jt'][j]])
    return [torch.stack(v).cuda().float() for v in (raw,target,smooth,jitter,clean,jtarget)]


def main(root):
    split,spec=protocol(root)
    if json.loads((root/'protocol.json').read_text())!=spec or not (root/'jitter/train/complete.json').exists():raise ValueError('Missing sealed train-only inputs')
    torch.cuda.set_per_process_memory_fraction(.105);torch.manual_seed(11);data=[]
    for r in split['train']:
        x,q,a=read_raw(DATA/'frozen_feats'/r['file'])
        with np.load(root/'jitter/train'/r['file']) as aux:
            data.append(dict(x=x,q=q,a=a,jt=aux['t'].copy(),jitter=torch.from_numpy(aux['translated'].copy()),clean=torch.from_numpy(aux['clean'].copy())))
    proj=fit_projection(data);base=FrameEncoder(proj).cuda().eval();torch.save(proj,root/'pca.pt')
    for r in data:r['target'],r['steady']=teacher(base,r)
    out=root/'models';out.mkdir(exist_ok=True);hashes={}
    for seed in spec['seeds']:
        for variant in spec['variants']:
            target=out/f'{variant}_s{seed}.pt'
            if not target.exists():
                torch.manual_seed(seed);m=FrameEncoder(proj).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.005);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,spec['steps'],eta_min=.00005);rng=np.random.default_rng(seed+61923);logs=[]
                for step in range(1,spec['steps']+1):
                    x,y,steady,jitter,clean,jt=sample(data,rng);z=m(x);zj=m(jitter);zc=m(clean);ref=m.anchor(x).detach()
                    preserve=F.mse_loss(z,y);d=z[:,1:12]-z[:,:11];td=y[:,1:12]-y[:,:11];velocity=F.mse_loss(d,td)
                    acceleration=((d[:,1:]-d[:,:-1]).square().mean(-1)*steady[:,1:-1]).mean()
                    noise=F.mse_loss(zj,zc)+.35*F.mse_loss(zj,jt)
                    relational=gram_loss(z[:,12:],ref[:,12:])+.5*gram_loss(z[:,12:].transpose(0,1),ref[:,12:].transpose(0,1))
                    loss=preserve+.9*velocity+1.2*acceleration+2.5*noise+(.18*relational if variant=='relation' else 0)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite encoder loss')
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step();scheduler.step()
                    if step==1 or step%200==0:
                        vals=[float(v.detach()) for v in (preserve,velocity,acceleration,noise,relational)];logs.append([step,*vals]);print(variant,seed,step,vals,flush=True)
                tmp=target.with_suffix('.part');torch.save(dict(model=m.cpu().state_dict(),projection=proj,seed=seed,variant=variant,steps=spec['steps']),tmp);tmp.replace(target)
                target.with_suffix('.json').write_text(json.dumps(dict(seed=seed,variant=variant,steps=spec['steps'],history=logs,trainable_parameters=sum(p.numel() for p in m.parameters()),sha256=sha256(target.read_bytes()).hexdigest()),indent=2))
            hashes[target.name]=sha256(target.read_bytes()).hexdigest()
    dest=root/'freeze.json';tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha256((root/'protocol.json').read_bytes()).hexdigest(),pca_sha256=sha256((root/'pca.pt').read_bytes()).hexdigest(),models=hashes),indent=2));tmp.replace(dest);print('sealed',len(hashes),'encoders',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
