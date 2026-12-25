"""Calibrate matched causal motor and goal-free identity readouts before opening test data."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from model import FrameEncoder,load_encoder
from prepare import DATA,protocol

IDENTITY=DATA/'grasp_branch/identity'
NAMES=['raw_dino','ema_dino','pca_anchor','inertia_v1c']+[f'{mode}_s{seed}' for seed in (11,22,33) for mode in ('no_relation','relation')]


class Source:
    def __init__(self,root,name):
        self.name=name;self.model=None
        if name=='pca_anchor':self.model=FrameEncoder(torch.load(root/'pca.pt',map_location='cpu',weights_only=True)).cuda().eval()
        elif name not in NAMES[:4]:self.model=load_encoder(root/'models'/f'{name}.pt')

    @torch.inference_mode()
    def encode(self,x,inertia=None):
        if self.name=='inertia_v1c':return inertia.cuda().float()
        x=x.cuda().float()
        if self.name=='raw_dino':return x
        if self.name=='ema_dino':
            # Batched lower-triangular causal EMA with the original first-frame initialization.
            n=len(x);idx=torch.arange(n,device=x.device);age=(idx[:,None]-idx[None]).clamp_min(0);w=.25*torch.pow(.75,age);w=w.tril();w[:,0]=torch.pow(.75,idx);return w@x
        if self.name=='pca_anchor':return self.model.anchor(x)
        return torch.cat([self.model(part) for part in x.split(128)])


def load_demos(rows):
    bank=[]
    for r in rows:
        with np.load(DATA/'frozen_feats'/r['file']) as f:
            a=f['actions'].astype('float32');x=np.concatenate([f['cls'],f['grid'].reshape(len(a),-1)],axis=1).astype('float16')
        with np.load(DATA/'encoder_v1c/features_all'/r['file']) as v:ia=v['trained'].astype('float16')
        bank.append(dict(**r,raw=torch.from_numpy(x),inertia=torch.from_numpy(ia),a=torch.from_numpy(a).cuda()))
    return bank


def fit_pca(source,train):
    # Equal per-episode sampling. Compute EMA on the real prefix before sampling.
    x=[]
    for e in train:
        idx=np.linspace(0,len(e['a'])-1,3,dtype=int)
        if source.name=='ema_dino':y=source.encode(e['raw'],e['inertia'])[idx]
        else:y=source.encode(e['raw'][idx],e['inertia'][idx])
        x.append(y)
    x=torch.cat(x);mu=x.mean(0);xc=x-mu;torch.manual_seed(18021)
    _,_,axes=torch.pca_lowrank(xc,q=72,center=False,niter=4);axes=axes[:,:64];sd=(xc@axes).std(0,unbiased=False).clamp_min(1e-4)
    return dict(mean=mu,basis=axes,std=sd)


def reduce_data(source,rows,pca):
    result=[]
    for e in rows:
        x=source.encode(e['raw'],e['inertia']);v=(((x-pca['mean'])@pca['basis'])/pca['std']).clamp(-8,8)
        result.append(dict(v=v,task=e['task'],id=e['id'],a=e['a']))
    return result


def words():
    with np.load(DATA/'text_clip.npz') as f:
        mask=f['mask'][...,None];return torch.tensor((f['tokens']*mask).sum(1)/mask.sum(1),device='cuda',dtype=torch.float32)


class MotorProbe(nn.Module):
    def __init__(self):
        super().__init__();self.visual=nn.Sequential(nn.Linear(64,80),nn.LayerNorm(80));self.goal=nn.Linear(512,80);self.gru=nn.GRU(80,80,batch_first=True);self.read=nn.Sequential(nn.LayerNorm(80),nn.Linear(80,80),nn.GELU(),nn.Linear(80,7))

    def forward(self,x,goal):return self.read(self.gru((self.visual(x)+self.goal(goal)[:,None]).tanh())[0])


@torch.inference_mode()
def predict(probe,rows,language,am,sd):
    result=[]
    for st in range(0,len(rows),16):
        rr=rows[st:st+16];x=pad_sequence([r['v'] for r in rr],batch_first=True);pred=probe(x,language[[r['task'] for r in rr]])
        for j,r in enumerate(rr):
            p=pred[j,:len(r['a'])];target=(r['a']-am)/sd;error=(p-target).abs();result.append(dict(episode=r['id'],task=r['task'],frames=len(p),mae=float(error.mean()),mae_xyz=float(error[:,:3].mean()),grip=float(((p[:,6]*sd[6]+am[6]>0)==(r['a'][:,6]>0)).float().mean())))
    return result


def fit_motor(train,val,lang,am,sd):
    torch.manual_seed(4411);rng=np.random.default_rng(9917);net=MotorProbe().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.01);checkpoints=[]
    for step in range(1,601):
        rr=[train[i] for i in rng.integers(len(train),size=20)];starts=[int(rng.integers(len(r['a'])-39)) for r in rr];x=torch.stack([r['v'][s:s+40] for r,s in zip(rr,starts)]);target=torch.stack([r['a'][s:s+40] for r,s in zip(rr,starts)])
        y=net(x,lang[[r['task'] for r in rr]]);loss=(y[:,5:]-(target[:,5:]-am)/sd).abs().mean();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step in (300,600):
            rows=predict(net.eval(),val,lang,am,sd);score=sum(r['frames']*r['mae'] for r in rows)/sum(r['frames'] for r in rows);checkpoints.append((score,step,{k:v.cpu().clone() for k,v in net.state_dict().items()}));net.train()
    return min(checkpoints,key=lambda c:c[0])


def load_twin(split):
    rows=[json.loads(s) for s in (IDENTITY/f'{split}.jsonl').read_text().splitlines()];group={}
    for r in rows:group.setdefault(r['path'],[]).append(r)
    out=[]
    for path,rr in sorted(group.items()):
        if split=='test':truth=json.loads((IDENTITY/'native'/(Path(path).stem+'.json')).read_text())['success'][0]
        else:truth=[next(r['continue_success'] for r in rr if c in r['instruction']) for c in ('white','red')]
        if sum(truth)!=1:continue
        with np.load(IDENTITY/'features'/Path(path).name) as z:raw=torch.from_numpy(z['raw'].copy());inertia=torch.from_numpy(z['inertia'].copy())
        out.append(dict(id=Path(path).stem,target=int(truth[0]),raw=raw,inertia=inertia))
    return out


def identity_x(source,rows):
    values=[]
    for r in rows:
        x=source.encode(r['raw'],r['inertia']);last=x[-4:].mean(0);values.append(torch.cat((last,last-x[:4].mean(0))))
    return torch.stack(values).double().cpu().numpy()


def balanced(y,score):return float(np.mean([np.mean((score[y==k]>=0)==bool(k)) for k in (0,1)]))


def fit_identity(source,train,val):
    XT=identity_x(source,train);XV=identity_x(source,val);mu=XT.mean(0);center=XT-mu;ev,U=np.linalg.eigh(center@center.T);axes=center.T@U[:,-3:]/np.sqrt(ev[-3:].clip(1e-9));y=np.array([r['target'] for r in train]);yv=np.array([r['target'] for r in val]);target=2*y-1;bias=target.mean();out={}
    for mode in ('full','leading_three','complement'):
        def transform(x):
            x=x-mu
            if mode=='leading_three':return x@axes
            if mode=='complement':return x-(x@axes)@axes.T
            return x
        xx=transform(XT);xv=transform(XV);scale=np.mean(np.sum(xx*xx,axis=1));K=xx@xx.T/scale;best=None
        for penalty in (.01,.1,1.,10.):
            weight=xx.T@np.linalg.solve(K+penalty*np.eye(len(y)),target-bias)/scale;s=xv@weight+bias;criterion=(balanced(yv,s),-float(np.mean(np.logaddexp(0,-(2*yv-1)*s))))
            if best is None or criterion>best[0]:best=(criterion,penalty,weight)
        out[mode]=dict(weight=torch.tensor(best[2]),penalty=best[1],validation_accuracy=best[0][0])
    return dict(mean=torch.tensor(mu),axes=torch.tensor(axes),bias=float(bias),readouts=out)


def main(root):
    if not (root/'freeze.json').exists():raise ValueError('Wait for six frozen representations')
    split,_=protocol(root);train=load_demos(split['train']);val=load_demos(split['validation']);t0=load_twin('train');v0=load_twin('validation');lang=words();out=root/'probes';out.mkdir(exist_ok=True)
    with np.load(DATA/'tokenizer5/tok7_lang_fixed10/norm.npz') as z:am=torch.as_tensor(z['a_mean'],device='cuda');sd=torch.as_tensor(z['a_std'],device='cuda')
    receipts={};torch.set_float32_matmul_precision('high')
    for name in NAMES:
        path=out/f'{name}.pt'
        if not path.exists():
            src=Source(root,name);pca=fit_pca(src,train);tr=reduce_data(src,train,pca);va=reduce_data(src,val,pca);value,step,model=fit_motor(tr,va,lang,am,sd);ident=fit_identity(src,t0,v0);tmp=path.with_suffix('.part');torch.save(dict(pca={k:v.cpu() for k,v in pca.items()},model=model,identity=ident,motor_step=step,validation_mae=value,am=am.cpu(),sd=sd.cpu()),tmp);tmp.replace(path);print('sealed probe',name,step,value,flush=True)
        receipts[name]=sha256(path.read_bytes()).hexdigest()
    target=root/'probe_freeze.json';tmp=target.with_suffix('.part');tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),encoder_freeze_sha256=sha256((root/'freeze.json').read_bytes()).hexdigest(),readouts=receipts,motor_inputs='64 training-only PCA components, frozen CLIP instruction, no proprio or prior command',motor_train=1183,motor_val=131,identity_train=120,identity_val=32),indent=2));tmp.replace(target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
