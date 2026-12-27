"""Frozen camera-only causal readouts and geometry on task-excluded robot demonstrations."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from train import atomic,sha
from straight_runtime import VisualStream


def read_design(base):
    split=json.loads((base/'design.json').read_text())['splits']
    return {key:[dict(r,values=dict(np.load(base/'episodes'/r['file']))) for r in rows] for key,rows in split.items()}


def collect(rows,stream,source):
    hx=[];hy=[];labels=[];geometry=[]
    for e in rows:
        f=e['values']
        with torch.no_grad():
            raw=f['inertia' if source=='inertia' else 'raw'];x=stream.from_cells(raw)
            if source=='ema':
                ema=[x[0]]
                for x0 in x[1:]:ema.append(.25*x0+.75*ema[-1])
                x=torch.stack(ema)
            t=torch.arange(1,len(x)-4,4,device=x.device)
            diff=x-x.roll(1,0)
            hx.append(torch.cat([x[t].flatten(1),diff[t].flatten(1)],1))
            a=torch.as_tensor(f['a'],device=x.device);q=torch.as_tensor(f['q'],device=x.device)
            hy.append(torch.cat([q[t],a[t],q[t+4]-q[t],(a[t]+a[t+1]+a[t+2]+a[t+3])/4],1))
            g=x[:,0];gg=g-g.mean(0);spec=torch.linalg.eigvalsh(gg.T@gg/len(gg)).clamp_min(0);total=spec.sum().clamp_min(1e-8)
            def turn(y):
                v=y.diff(dim=0);return 1-torch.nn.functional.cosine_similarity(v[:-1],v[1:],dim=-1,eps=1e-6).mean()
            geometry.append([float(turn(g)),float(turn(x[:,1:])),float(total.square()/spec.square().sum().clamp_min(1e-12)),float(spec[-3:].sum()/total),float(diff[1:].square().mean().sqrt())])
            labels.append(dict(id=e['id'],task=e['task'],n=len(t)))
    return torch.cat(hx),torch.cat(hy),labels,geometry


def run(root,base,arm,ck):
    out=root/'probes';out.mkdir(exist_ok=True)
    design=out/'protocol.json';spec=dict(train=sha(base/'design.json'),regularization=[.0001,.001,.01,.1],
        inputs='Image-only current regional tokens and measured backward difference, every fourth timestamp; history never crosses an episode.',
        targets=['current measured robot state(8)','expert command at current tick(7)','four-tick future state displacement(8)','mean next four expert commands(7)'],
        selection='Single source-validation calibration lambda minimizes equal-group mean normalized MAE. Report all task-held-out episodes, aggregated by episode then task. Original source PCA unchanged.',
        geometry=['global signed turn loss','mean local signed turn loss','within-episode scene participation ratio','first three scene PC fraction','full representation step RMS'],code=sha(Path(__file__)))
    if design.exists():assert json.loads(design.read_text())==spec
    else:atomic(design,spec)
    path=out/(arm+'.json')
    if path.exists():return
    stream=VisualStream(ck,base/'projections.npz')
    rows=read_design(base);source=arm if ck is None else 'raw'
    xx,yy,_,_=collect(rows['train'],stream,source);mx=xx.mean(0);sx=xx.std(0).clamp_min(.0001);my=yy.mean(0);sy=yy.std(0).clamp_min(.0001)
    x=(xx-mx)/sx;y=(yy-my)/sy;del xx,yy
    cov=x.T@x/len(x);cross=x.T@y/len(x);del x,y
    valx,valy,_,_=collect(rows['validation'],stream,source);valx=(valx-mx)/sx;valy=(valy-my)/sy
    regs=spec['regularization'];fits=[];scores=[];groups=[slice(0,8),slice(8,15),slice(15,23),slice(23,30)]
    for alpha in regs:
        w=torch.linalg.solve(cov+alpha*torch.eye(len(cov),device=cov.device),cross)
        gap=(valx@w-valy).abs().mean(0)
        scores.append(float(torch.stack([gap[g].mean() for g in groups]).mean()));fits.append(w)
    i=int(np.argmin(scores));w=fits[i];lock=out/(arm+'_lock.json')
    atomic(lock,dict(source_model=sha(ck) if ck else source,regularizer=regs[i],validation=scores,protocol=sha(design)))
    tx,ty,ids,geom=collect(rows['unseen'],stream,source)
    pred=((tx-mx)/sx)@w;err=(pred-(ty-my)/sy).abs()
    gaps=[];start=0
    for j,r in enumerate(ids):
        e=err[start:start+r['n']].mean(0);start+=r['n']
        gaps.append(dict(r,normalized_mae=[float(e[g].mean()) for g in groups],native_command_mae=float((e*sy)[8:15].mean()),geometry=geom[j]))
    assert start==len(err)
    tasks=np.asarray([r['task'] for r in gaps]);metrics=np.array([r['normalized_mae']+[r['native_command_mae']]+r['geometry'] for r in gaps]);u=np.unique(tasks)
    means=np.stack([metrics[tasks==t].mean(0) for t in u]);rng=np.random.default_rng(12891);boot=means[rng.integers(len(u),size=(10000,len(u)))].mean(1)
    atomic(path,dict(model=arm,task_ids=u.tolist(),task_means=means.tolist(),macro=means.mean(0).tolist(),interval=np.percentile(boot,[2.5,97.5],axis=0).tolist(),rows=gaps,freeze=sha(lock)))
    print(arm,means.mean(0).round(4).tolist(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('arm');p.add_argument('ck',nargs='?',type=Path);a=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');run(a.root,a.base,a.arm,a.ck)

