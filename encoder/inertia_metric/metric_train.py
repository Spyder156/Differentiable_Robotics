"""Learn a frame-local visual subspace that retains physical change while rejecting camera translations."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import torch
from model import FrameEncoder
from prepare import DATA,protocol
from representation import measures
from state_train import raw,file_hash,ema

DIM=384
OUT=192


class TokenPCA:
    def __init__(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=True);self.base=FrameEncoder(ck['tokens']).cuda().eval();self.mu=ck['mean'].cuda();self.linear=ck['axes'].cuda()/ck['std'].cuda()
    @torch.inference_mode()
    def __call__(self,x):return (self.base.anchor(x.cuda().float())-self.mu)@self.linear


def fit_compression(previous,root,train):
    tokens=torch.load(previous/'pca.pt',map_location='cpu',weights_only=True);anchor=FrameEncoder(tokens).cuda().eval();n=0;mu=torch.zeros(2304,device='cuda',dtype=torch.float64);cov=torch.zeros(2304,2304,device='cuda',dtype=torch.float64)
    with torch.inference_mode():
        for e in train:
            x,_,_=raw(e);t=np.linspace(0,len(x)-1,12,dtype=int);v=anchor.anchor(x[t].cuda().float()).double();mu+=v.sum(0);cov+=v.T@v;n+=len(v)
        mu/=n;cov=cov/n-mu[:,None]*mu[None];ev,V=torch.linalg.eigh(cov);axes=V[:,-DIM:].flip(1);std=ev[-DIM:].flip(0).clamp_min(.0001).sqrt();torch.save(dict(tokens=tokens,mean=mu.cpu().float(),axes=axes.cpu().float().contiguous(),std=std.cpu().float()),root/'compression.pt')


def paired_jitter(previous,tag,row,compress):
    with np.load(previous/'jitter'/tag/row['file']) as f:
        xy=f['xy'];size=np.max(abs(xy),axis=1);return compress(torch.from_numpy(f['translated']))-compress(torch.from_numpy(f['clean'])),size


def covariances(train,previous,compress):
    motion=torch.zeros(DIM,DIM,device='cuda',dtype=torch.float64);noise=torch.zeros_like(motion);rng=np.random.default_rng(6041)
    for e in train:
        x,q,_=raw(e);idx=np.sort(rng.choice(len(x)-6,24,replace=False));q=q.cuda();z=compress(x);u=torch.tensor(idx,device='cuda')
        for lag in (1,3,6):
            # Larger measured changes receive greater weight; all differences come from unperturbed demonstrations.
            end=q[u+lag];start=q[u];pos=(end[:,:3]-start[:,:3]).norm(dim=1)/.012;rot=(end[:,3:6]-start[:,3:6]).norm(dim=1)/.10;jaw=abs((end[:,6]-end[:,7])-(start[:,6]-start[:,7]))/.006;w=(pos.square()+rot.square()+jaw.square()).sqrt().clamp(.05,3)
            step=(z[u+lag]-z[u]).double()*(w/lag).sqrt()[:,None];motion+=step.T@step
        d,size=paired_jitter(previous,'train',e,compress);d=d.double()/torch.tensor(size,device='cuda')[:,None];noise+=d.T@d
    return motion/(motion.trace()/DIM),noise/(noise.trace()/DIM)


def subspace(M,N,alpha,beta):
    eye=torch.eye(DIM,device=M.device,dtype=M.dtype);den=alpha*eye+(1-alpha)*N;num=(1-beta)*eye+beta*M
    ev,U=torch.linalg.eigh(den);inv=(U*ev.clamp_min(1e-7).rsqrt())@U.T;A=inv@num@inv;_,V=torch.linalg.eigh((A+A.T)/2);span=inv@V[:,-OUT:];W,_=torch.linalg.qr(span,mode='reduced');return W.float()


class MetricSource:
    def __init__(self,root,name,pj=None):
        self.name=name;self.project=pj if pj is not None else TokenPCA(root/'compression.pt');data=torch.load(root/'metric.pt',map_location='cuda',weights_only=True);self.alpha=data['ema'] if name=='ema_matched' else None;self.W=data['weights']['pca192' if self.alpha is not None else name]
    def encode_projected(self,x):
        x=x@self.W;return x if self.alpha is None else ema(x[None],self.alpha)[0]
    @torch.inference_mode()
    def encode(self,x,unused=None):return self.encode_projected(self.project(x))


NAMES=['pca192','metric','motion_only','nuisance_only','rotated11','rotated22','rotated33','ema_matched']


def rank_correlation(a,b):
    a=a.argsort().argsort().float();b=b.argsort().argsort().float();a-=a.mean();b-=b.mean();return float((a*b).sum()/(a.norm()*b.norm()).clamp_min(.001))


@torch.inference_mode()
def run(previous,root):
    root.mkdir(exist_ok=True);split,_=protocol(previous);plan=dict(source_manifest=file_hash(DATA/'multichunk/cache/manifest.json'),train_pairs=len(split['train'])*6,temperature='source-PCA 384 whitened coordinates, orthogonal 192-row output',alpha=[.1,.3,.6,.9],beta=[.2,.55,.85],selection='Minimize median source-validation one-pixel shift divided by RMS natural frame displacement. Require source-validation pairwise distance Spearman >=.78 relative to PCA192 and median within-episode top-3 variance <=PCA192+.12. Fallback alpha=.6,beta=.55. Neither native held scenes nor target demos select weights.',controls=NAMES,validation_ema='Match median frame RMS displacement divided by within-episode centered RMS extent on the source validation states. Grid .05:.025:1.00.',previous_exposure='Existing ten-task and 16-scene physical sets were previously studied; reserve fresh tasks 2 and 6 in each of four suites, starts 9 and 35, for locked external physical replication if the metric is promising.')
    pp=root/'plan.json'
    if pp.exists() and json.loads(pp.read_text())!=plan:raise ValueError('Plan changed')
    pp.write_text(json.dumps(plan,indent=2));torch.set_float32_matmul_precision('highest');fit_compression(previous,root,split['train']);pj=TokenPCA(root/'compression.pt');M,N=covariances(split['train'],previous,pj);val=[]
    for r in split['validation']:
        x,_,_=raw(r);z=pj(x);d,sz=paired_jitter(previous,'validation',r,pj);val.append((z,d,sz))
    eye=torch.eye(DIM,device='cuda')[:,:OUT];pts=torch.cat([z[np.linspace(0,len(z)-1,4,dtype=int)] for z,d,s in val]);rng=np.random.default_rng(55114);ii=rng.integers(len(pts),size=(3000,2));df=pts[ii[:,0]]-pts[ii[:,1]];ref=(df@eye).norm(dim=1)
    def metrics(W,alpha=None):
        turns=[];ranks=[];noise=[];speeds=[]
        for z,jitter,sz in val:
            y=z@W
            if alpha is not None:y=ema(y[None],alpha)[0]
            delta=y[1:]-y[:-1];speed=delta.norm(dim=1).square().mean().sqrt();spread=(y-y.mean(0)).norm(dim=1).square().mean().sqrt();speeds.append(float(speed/spread));g=measures(y.cpu().numpy());ranks.append(g['top3_variance']);turns.append(g['median_full_dim_turn_deg']);noise.append(float(torch.median((jitter[sz==1]@W).norm(dim=1))/speed))
        return dict(turn=float(np.median(turns)),pc3=float(np.median(ranks)),jitter=float(np.median(noise)),frequency=float(np.median(speeds)),correlation=rank_correlation(ref,(df@W).norm(dim=1)))
    base=metrics(eye);grid=[];candidates=[]
    for alpha in plan['alpha']:
        for beta in plan['beta']:
            W=subspace(M,N,alpha,beta);m=metrics(W);eligible=m['correlation']>=.78 and m['pc3']<=base['pc3']+.12;grid.append(dict(alpha=alpha,beta=beta,eligible=eligible,**m));
            if eligible:candidates.append((m['jitter'],alpha,beta))
    _,alpha,beta=min(candidates) if candidates else (0,.6,.55);selected=subspace(M,N,alpha,beta);target=metrics(selected);weights=dict(pca192=eye,metric=selected,motion_only=subspace(M,torch.eye(DIM,device='cuda',dtype=M.dtype),alpha,beta),nuisance_only=subspace(M,N,alpha,0.));
    for seed in (11,22,33):
        torch.manual_seed(seed);Q,_=torch.linalg.qr(torch.randn_like(N));weights[f'rotated{seed}']=subspace(M,Q@N@Q.T,alpha,beta)
    def frequency(a):
        values=[]
        for x,_,_ in val:
            y=ema((x@eye)[None],float(a))[0];values.append(float(torch.diff(y,dim=0).square().mean().sqrt()/(y-y.mean(0)).square().mean().sqrt()))
        return float(np.median(values))
    ema_grid=[(a,frequency(a)) for a in np.linspace(.05,1.,39)];ema_alpha,match=min(ema_grid,key=lambda v:abs(v[1]-target['frequency']));torch.save(dict(weights={k:W.cpu().contiguous() for k,W in weights.items()},ema=float(ema_alpha)),root/'metric.pt');cal=dict(selected=[alpha,beta],baseline=base,metric=target,grid=grid,ema=[float(ema_alpha),match],validation_episodes=len(val));(root/'calibration.json').write_text(json.dumps(cal,indent=2));tmp=root/'freeze.tmp';tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),files={f:file_hash(root/f) for f in ['plan.json','compression.pt','metric.pt','calibration.json']}),indent=2));tmp.replace(root/'freeze.json');print('sealed',alpha,beta,base,target,ema_alpha,match,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.previous,a.root)
