"""Cross original cameras at an identical region width, metric and cache precision."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(p):return json.loads(p.read_text())


def data(root,rows,mode,scales,metric,fresh):
    h=[];eff=[];goal=[]
    for r in rows:
        with np.load(root/'precision_physical/features'/(r['key']+'.npz')) as file:
            x=file[mode]
        if mode.startswith('dino'):
            x=(x*scales).astype(np.float16).astype(np.float32)
        else:
            # v1c white32 / whitebf already passed through the source FP16 cell codec.
            x=x.astype(np.float16).astype(np.float32)
        if metric=='native':x=x/scales
        ends=x[4:].reshape(7,-1,544)[:,[3,7] if fresh else [0,1]]
        h.append(x[3]);eff.append(ends-x[3]);goal.append(ends)
    return np.stack(h),np.stack(eff),np.stack(goal)


def predictions(train,query):
    h,e,_=train;x,_,goals=query;sd=h.std(0,ddof=1).clip(.001)
    ranked=np.argsort(((x[:,None]-h[None])**2/sd**2).mean(2),axis=1,kind='stable')
    cache={}
    for k in (1,4,16,64,240):
        forecast=x[:,None,None]+e[ranked[:,:k]].mean(1)
        cost=((forecast[:,:,None]-goals[:,None])**2).mean(-1)
        cache[k]=cost.argmin(1)
    return cache


def study(root):
    from precision_report import pool,estimate
    out=root/'precision_physical';old=read(root/'counterfactual/protocol.json')['rows'];tr=[r for r in old if r['split']=='train'];va=[r for r in old if r['split']=='validation'];test=read(out/'protocol.json')['rows']
    scales={}
    with np.load(root/'runtime/projections.npz') as f:
        for i,name in [(0,'dino'),(2,'inertia')]:
            scales[name]=np.concatenate([np.linalg.norm(f['basis'+str(i)],axis=0),np.tile(np.linalg.norm(f['basis'+str(i+1)],axis=0),16)])
    selection={};features={}
    for precision in ['32','bf']:
        for encoder in ['dino','inertia']:
            mode=('dino' if encoder=='dino' else 'white')+precision
            for metric in ['white','native']:
                key=f'{encoder}_{precision}_{metric}';s=scales[encoder]
                train=data(root,tr,mode,s,metric,False);val=data(root,va,mode,s,metric,False);pred=predictions(train,val)
                scores={k:(v==np.arange(7)[None,:,None]).mean((0,1)).tolist() for k,v in pred.items()}
                choose=[int(max(scores,key=lambda k:scores[k][t])) for t in (0,1)]
                selection[key]=dict(k=choose,validation=scores)
                features[key]=(train,mode,s,metric)
    lock=out/'matched_camera_lock.json';lock.write_text(json.dumps(dict(selection=selection,
       origin='Supplementary equal-width comparison added after the primary precision panel was inspected, including some DINO and v1c results. No fresh cohort is claimed. Only 60 source validation states determine K. Same 17 cells × 32 principal components, same FP16 projected cell codec, source native vs whitened metric crossed explicitly for each encoder and computation precision.'),indent=2))
    results={}
    for key,(train,mode,s,metric) in features.items():
        pv=predictions(train,data(root,test,mode,s,metric,True));kk=selection[key]['k'];sel=np.stack([pv[k][:,:,t] for t,k in enumerate(kk)],1)
        rows=[]
        for i,r in enumerate(test):
            with np.load(out/'scenes'/(r['key']+'.npz')) as f:q=f['q'][:,[3,7]]
            rec=[]
            for t in range(2):
                z=q[:,t];picked=sel[i,t];ee=np.linalg.norm(1000*(z[picked,:3]-z[:,:3]),axis=1);jaw=1000*(z[:,6]-z[:,7]);rec.append([float((picked==np.arange(7)).mean()),float(ee.mean()),float(np.abs(jaw[picked]-jaw).mean())])
            rows.append(dict(key=r['key'],suite=r['suite'],task=r['task'],results=rec))
        results[key]=rows
    summaries={key:{part:estimate(pool(v,part)) for part in ('all','familiar','excluded')} for key,v in results.items()}
    contrasts={}
    for precision in ['32','bf']:
        for metric in ['white','native']:
            a,b=f'inertia_{precision}_{metric}',f'dino_{precision}_{metric}'
            contrasts[a+' minus '+b]={part:estimate(pool(results[a],part)-pool(results[b],part)) for part in ('all','familiar','excluded')}
    (out/'matched_camera.json').write_text(json.dumps(dict(results=summaries,contrasts=contrasts,metrics=['correct physical command','EE goal error mm','jaw goal error mm'],rows=results),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();study(a.root)

