"""Learn terminal routing from actual source misses. Control for exposure and optimization budget."""
import sys,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from native_anchor import AnchorAssets
import outcome_credit as credit
from prospective_eval import new_inputs,scores
from standalone import train
def wait_files(folder,n,ext='json'):
    while len([p for p in folder.glob('*.'+ext) if not p.stem.endswith('_terminal')])<n:time.sleep(3)
def feature_paths(folder):return sorted(p for p in folder.glob('*.npz') if not p.stem.endswith('_terminal'))
def source_labels(ids,path):return credit.labels(ids,path)
def fit(root,storage,assets,proj):
    ident=Path(sys.argv[2]);x,ids,_=credit.gather(range(30),range(4),None,assets,proj);v,vi,_=credit.gather(range(30,38),range(4),None,assets,proj)
    ya=credit.labels(ids);vy=credit.labels(vi)
    wait_files(storage/'train',80);wait_files(storage/'validation',32)
    xx,ki=new_inputs(feature_paths(storage/'train'),assets,proj);vv,kv=new_inputs(feature_paths(storage/'validation'),assets,proj)
    yx=source_labels(ki,storage/'train');yv=source_labels(kv,storage/'validation')
    nominal=[]
    for uid in ki:
        g,r,_,color=uid.split('_');nominal.append(ids.index(f'i{int(g[1:]):03}_s{int(r[1:]):02}_{color}'))
    V=torch.cat([v,vv]);VY=np.concatenate([vy,yv]);Y=lambda a:torch.as_tensor(np.diff(a,axis=1)[:,0].copy(),device='cuda',dtype=torch.float32)
    stats={}
    for variant,X,ys in [('expanded',torch.cat([x,xx]),np.concatenate([ya,yx])),('resampled',torch.cat([x,x[nominal]]),np.concatenate([ya,ya[nominal]]))]:
        for m in ['query_geometry','query_scalar']:
            for seed in [11,22,33]:
                path=storage/f'{variant}_{m}_{seed}.pt'
                train(X,Y(ys),V,Y(VY),m,seed,path)
            preds=np.array([scores(V,storage/f'{variant}_{m}_{seed}.pt',m,'full')for seed in [11,22,33]])
            for label,s in zip(['11','22','33','ensemble'],[*preds,preds.mean(0)]):
                possible=np.r_[np.nextafter(s.min(),-np.inf),np.unique(s),np.inf]
                def utility(t):
                    take=s>t;return (VY[np.arange(len(s)),take.astype(int)]-.25*take).mean()
                best=max(possible,key=lambda t:(utility(t),t))
                stats[f'{variant}_{m}_{label}']=dict(median=float(np.median(s)),price_calibrated=float(min(best,10.)),fixed_price=.25,validation_budget=len(s),train_examples=len(ys))
    (storage/'source_thresholds.json').write_text(json.dumps(stats,indent=2))
    (storage/'freeze.json').write_text(json.dumps(dict(time=time.time(),models={p.name:sha256(p.read_bytes()).hexdigest() for p in storage.glob('*.pt')},source_thresholds=sha256((storage/'source_thresholds.json').read_bytes()).hexdigest(),train_native_receipts=len(list((storage/'train').glob('*.json'))),validation_native_receipts=len(list((storage/'validation').glob('*.json')))),indent=2))
def issue(root,storage,assets,proj):
    thresholds=json.loads((storage/'source_thresholds.json').read_text());wait_files(storage/'test',96,'npz');issued={}
    for cohort,folder in [('reused',root/'prospective/prefixes'),('new',storage/'test')]:
        X,keys=new_inputs(feature_paths(folder),assets,proj);arm={}
        for variant in ['expanded','resampled']:
            for m in ['query_geometry','query_scalar']:
                v=np.array([scores(X,storage/f'{variant}_{m}_{seed}.pt',m,'full') for seed in [11,22,33]])
                for seed,s in zip(['11','22','33','ensemble'],[*v,v.mean(0)]):
                    k=f'{variant}_{m}_{seed}';rules={rule:(s>thresholds[k][rule]).tolist() for rule in ['median','price_calibrated','fixed_price']}
                    y=s.reshape(-1,2);rules['paired']=np.c_[y[:,0]>y[:,1],y[:,1]>=y[:,0]].reshape(-1).tolist()
                    arm[k]=dict(scores=s.tolist(),rules=rules)
        issued[cohort]=dict(ids=keys,arms=arm)
    (storage/'issued.json').write_text(json.dumps(issued,indent=2))
def analyze(root,storage):
    issued=json.loads((storage/'issued.json').read_text());res={}
    for cohort,entries in issued.items():
        folder=storage/'test' if cohort=='new' else root/'prospective/prefixes'
        a=source_labels(entries['ids'],folder);meta=[json.loads((folder/(k.rsplit('_',1)[0]+'.json')).read_text()) for k in entries['ids']]
        conditions=np.array([r['condition']for r in meta]);groups=np.array([r['group']for r in meta]);gain=a[:,1]-a[:,0];res[cohort]={}
        for cond in [*np.unique(conditions),'all']:
            mask=np.ones(len(a),bool) if cond=='all' else conditions==cond
            nr=mask.sum();out={}
            for k,v in entries['arms'].items():
                rec={}
                for rule,flags in v['rules'].items():
                    d=np.asarray(flags,int);goals=a[np.arange(len(d)),d];n=int(d[mask].sum())
                    rec[rule]=dict(success=int(goals[mask].sum()),calls=n,net_utility=float((goals[mask]-.25*d[mask]).mean()),both_retried=int((d[mask].reshape(-1,2).sum(1)==2).sum()),by_layout=[[int(goals[mask&(groups==j)].sum()),int(d[mask&(groups==j)].sum())]for j in range(8)],same_calls_oracle=int(a[mask,0].sum()+sum(sorted(gain[mask],reverse=True)[:n])),same_calls_uniform_expected=float(a[mask,0].sum()+gain[mask].mean()*n))
                out[k]=rec
            res[cohort][cond]=dict(n=int(nr),none=int(a[mask,0].sum()),always=int(a[mask,1].sum()),oracle=int(a[mask].max(1).sum()),empty_continuation=int((a[mask,0].reshape(-1,2).sum(1)==0).sum()),arms=out)
    (storage/'results.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
    root=Path(sys.argv[1]);storage=Path(sys.argv[3]);stage=sys.argv[4]
    if stage=='score':wait_files(storage/'test',96);analyze(root,storage)
    else:
        assets=AnchorAssets()
        with np.load('/dev/shm/dec27_repr/projections.npz') as f:proj=[torch.as_tensor(f[k],device='cuda')for k in ['mu0','basis0','mu1','basis1']]
        if stage=='train':fit(root,storage,assets,proj)
        else:issue(root,storage,assets,proj)
