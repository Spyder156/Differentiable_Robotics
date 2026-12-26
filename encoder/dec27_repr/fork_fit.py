"""Freeze standalone payoff models and audit both independent and budgeted action choices."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from fork_features import ROOT,NATIVE,ID,sha
sys.path.insert(0,str(NATIVE/'code'));old=sys.argv;sys.argv=[old[0],str(NATIVE),str(ID)]
import standalone
import outcome_credit as credit
sys.argv=old
ARMS=['query_geometry','query_scalar']


def table(path,src):
    with np.load(path) as f:return torch.as_tensor(f[src],device='cuda'),f['ids'].tolist()


def ledger(scores,cal,ids):
    s=np.array(scores);th=float(np.median(cal));prefix=[k.rsplit('_',1)[0] for k in ids]
    conditions=np.array([k.rsplit('_',1)[1] for k in prefix]);exact=np.zeros(len(s),bool)
    for c in set(conditions):
        available=np.flatnonzero(conditions==c);ordered=sorted(available,key=lambda i:(-s[i],ids[i]));exact[ordered[:len(ordered)//2]]=True
    pooled=np.zeros(len(s),bool);rank=sorted(range(len(s)),key=lambda i:(-s[i],ids[i]));pooled[rank[:len(rank)//2]]=True
    pair=s.reshape(-1,2);paired=np.stack([pair[:,0]>pair[:,1],pair[:,1]>=pair[:,0]],1).flatten()
    return dict(score=s.tolist(),threshold=(s>th).tolist(),cutoff=th,half=exact.tolist(),half_pooled=pooled.tolist(),paired=paired.tolist())


def analyze(doc):
    ids=doc['ids'];labels=credit.labels(ids,NATIVE/'prospective/prefixes')
    condition=[];group=[]
    for k in ids:
        d=json.loads((NATIVE/'prospective/prefixes'/(k.rsplit('_',1)[0]+'.json')).read_text())
        condition.append(d['condition']);group.append(d['group'])
    condition=np.array(condition);group=np.array(group);idx=np.arange(len(ids));out={}
    for c in ['nominal','wide','offset','all']:
        use=np.ones(len(ids),bool) if c=='all' else condition==c
        section={'control':dict(continue_only=int(labels[use,0].sum()),retry_only=int(labels[use,1].sum()),oracle=int(labels[use].max(1).sum()),n=int(use.sum()))};matrix={}
        for key,arm in doc['arms'].items():
            res={}
            for r in ['threshold','half','half_pooled','paired']:
                dec=np.array(arm[r],int);y=labels[idx,dec]
                res[r]=dict(success=int(y[use].sum()),calls=int(dec[use].sum()),by_layout=[int(y[use&(group==g)].sum()) for g in np.unique(group)])
                matrix[key,r]=y
            section[key]=res
        pairs={}
        keys=sorted(doc['arms'])
        for src in ['raw','ema','inertia']:
            for p in ['clean','jitter']:
                g=f'{src}_query_geometry_{p}_ensemble';f=f'{src}_query_scalar_{p}_ensemble'
                if g not in keys or f not in keys:continue
                for rule in ['threshold','half','paired']:
                    a,b=matrix[g,rule],matrix[f,rule];groups=[(a-b)[use&(group==v)].mean() for v in np.unique(group)]
                    z=np.random.default_rng(727).choice(groups,(10000,len(groups))).mean(1)
                    pairs[g+'_vs_scalar_'+rule]=dict(delta=float(np.mean(groups)),interval=np.percentile(z,[2.5,97.5]).tolist(),wins=int(np.sum((a>b)&use)),losses=int(np.sum((a<b)&use)))
        section['paired_geometry_differences']=pairs;out[c]=section
    return out


def main():
    models=ROOT/'models';models.mkdir(exist_ok=True);torch.set_num_threads(1)
    for src in ['raw','ema','inertia']:
        x,ids=table(ROOT/'train_clean.npz',src);v,vi=table(ROOT/'val_clean.npz',src)
        target=lambda u:torch.as_tensor(np.diff(credit.labels(u),axis=1)[:,0].copy(),device='cuda',dtype=torch.float32)
        y=target(ids);vy=target(vi)
        for m in ARMS:
            for seed in [11,22,33]:
                p=models/f'{src}_{m}_{seed}.pt'
                if not p.exists():standalone.train(x,y,v,vy,m,seed,p)
            print('trained',src,m,flush=True)
    files=list(models.glob('*.pt'));assert len(files)==18
    (ROOT/'lock.json').write_text(json.dumps({p.name:sha(p) for p in files}))
    arms={};parity={}
    for src in ['raw','ema','inertia']:
        v,_=table(ROOT/'val_clean.npz',src)
        for perturb in ['clean','jitter']:
            z,ids=table(ROOT/f'test_{perturb}.npz',src)
            for m in ARMS:
                s=[];cal=[]
                for seed in [11,22,33]:
                    p=models/f'{src}_{m}_{seed}.pt';ss=credit.forecast(z,p,m);vv=credit.forecast(v,p,m);s.append(ss);cal.append(vv)
                    arms[f'{src}_{m}_{perturb}_{seed}']=ledger(ss,vv,ids)
                    if src=='raw' and perturb=='clean':
                        reference=NATIVE/'standalone'/f'{m}_{seed}.pt';old=credit.forecast(z,reference,m)
                        parity[m+str(seed)]=dict(max_abs=float(np.max(np.abs(ss-old))),same_sign=float(np.mean((ss>0)==(old>0))))
                arms[f'{src}_{m}_{perturb}_ensemble']=ledger(np.mean(s,0),np.mean(cal,0),ids)
    doc=dict(ids=ids,arms=arms,raw_reference_parity=parity)
    (ROOT/'issued.json').write_text(json.dumps(doc))
    (ROOT/'results.json').write_text(json.dumps(analyze(doc)))
    print('Completed standalone decisions',len(arms),len(ids),parity,flush=True)
if __name__=='__main__':main()

