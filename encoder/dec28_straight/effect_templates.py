"""Source-only action-effect retrieval and linear superposition reference for visual planning."""
import argparse,json,time
from pathlib import Path
import numpy as np
from train import atomic,sha


def unpack(folder,rows):
    h=[];ends=[];q=[]
    for r in rows:
        with np.load(folder/'features'/(r['key']+'.npz')) as f:h.append(f['hist']);ends.append(f['future']);q.append(f['q'][:,-1])
    return np.asarray(h,dtype='float32'),np.asarray(ends,dtype='float32'),np.asarray(q,dtype='float32')


def fit(src_h,src_f):
    x=src_h[:,-1].reshape(len(src_h),-1);mu=x.mean(0);sd=x.std(0).clip(.001)
    # Scale across source physical starts only. Euclidean goal distance stays in the
    # common whitened camera token coordinates, just as the visual JEPA baseline.
    effects=src_f-src_h[:,-1,None,None]
    return (x-mu)/sd,mu,sd,effects


def predict(model,h,k,composed):
    x,mu,sd,effects=model;q=(h[-1].reshape(1,-1)-mu)/sd
    idx=np.argsort(np.sum((x-q)**2,axis=1),kind='stable')[:k]
    m=effects[idx].mean(0)
    if composed:
        return (h[-1]+m[:,0,None]+(m[:,1]-m[:,0])[None]).reshape(-1,17,32)
    return h[-1]+m[:,1]


def evaluate(model,h,goal,q,rows,k,composed=False):
    records=[]
    for i,r in enumerate(rows):
        pred=predict(model,h[i],k,composed);end=goal[i] if composed else goal[i,:,1]
        cost=((pred[:,None]-end[None])**2).mean((2,3));chosen=cost.argmin(0);xyz=1000*q[i,:,:3];jaw=1000*(q[i,:,6]-q[i,:,7]);n=len(chosen)
        mask=np.arange(n)//7!=np.arange(n)%7 if composed else np.ones(n,bool);truth=np.arange(n)[mask];sel=chosen[mask]
        e=np.linalg.norm(xyz[sel]-xyz[truth],axis=1);j=abs(jaw[sel]-jaw[truth])
        records.append(dict(key=r['key'],task=r['task'],suite=r.get('suite','10'),choice=chosen.tolist(),correct=float((sel==truth).mean()),eef=float(e.mean()),jaw=float(j.mean()),within=float(((e<=3)&(j<=5)).mean())))
    return records


def run(root,composed):
    folder=root/'counterfactual';dest=folder/'templates';dest.mkdir(exist_ok=True)
    plan=dest/'plan.json';spec=dict(method='No learned visual or dynamic features. Retrieve K source starts by source-standardized initial 544D camera code and average their observed physical command-specific camera displacements. Add the initial query state back. Enumerate seven constant commands or add first four-tick displacement of command i to conditional last four-tick displacement of command j for all 49 paths.',candidate_neighbors=[1,4,16,64,240],selection='Highest seven-way source validation accuracy; fixed ordered tie break. Report both all 240 source templates and the calibrated K. No corresponding native evaluation outcomes have been consulted to design this control; some source-validation neural forecasts were seen.',code=sha(Path(__file__)))
    if plan.exists():assert json.loads(plan.read_text())==spec
    else:atomic(plan,spec)
    for f in ['features_train.complete','features_novel.complete']:
        while not (folder/f).exists():time.sleep(10)
    meta=json.loads((folder/'protocol.json').read_text())['rows'];tr=[r for r in meta if r['split']=='train'];va=[r for r in meta if r['split']=='validation'];te=[r for r in meta if r['split']=='novel']
    h,g,q=unpack(folder,tr);model=fit(h,g);h,g,q=unpack(folder,va);Ks=spec['candidate_neighbors'];val=[]
    for k in Ks:val.append(np.mean([r['correct'] for r in evaluate(model,h,g,q,va,k)]))
    best=Ks[int(np.argmax(val))];lock=dest/'freeze.json';fixed=dict(plan=sha(plan),k=best,validation=val,source_train=len(tr))
    if lock.exists():assert json.loads(lock.read_text())==fixed
    else:atomic(lock,fixed)
    if not composed:
        h,g,q=unpack(folder,te);result={str(k):evaluate(model,h,g,q,te,k) for k in dict.fromkeys([240,best])}
        atomic(dest/'seven.json',dict(freeze=sha(lock),results=result));print('template',best,val,{k:np.mean([r['correct'] for r in v]) for k,v in result.items()},flush=True);return
    from pixel_camera import PixelCamera
    import torch
    composition=root/'composition';rs=json.loads((composition/'protocol.json').read_text())['items']
    camera=PixelCamera(root/'dino',root/'data/projections.npz').cuda().eval();h=[];g=[];q=[]
    for r in rs:
        with np.load(composition/'scenes'/(r['key']+'.npz')) as f:
            with torch.inference_mode():
                rgb=np.concatenate([f['history'],f['endpoints']]);z=torch.cat([camera.cells(camera.prefix(chunk)) for chunk in np.array_split(rgb,3)]).cpu().numpy()
            h.append(z[:4]);g.append(z[4:]);q.append(f['state'])
    results={str(k):evaluate(model,np.stack(h),np.stack(g),np.stack(q),rs,k,True) for k in dict.fromkeys([240,best])}
    atomic(dest/'composed.json',dict(freeze=sha(lock),results=results));print('template composed', {k:np.mean([r['correct'] for r in v]) for k,v in results.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--composed',action='store_true');a=p.parse_args();run(a.root,a.composed)

