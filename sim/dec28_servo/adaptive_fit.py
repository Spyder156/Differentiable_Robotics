"""Calibrate state conditioning and online update strength with physical source-only alternatives."""
from pathlib import Path
import json,sys
import numpy as np
from adaptive import nearby,correction,PHI
from protocol import sha,save


def load(study,rows,w):
    start=[];out=[]
    for r in rows:
        with np.load(study/'counterfactual/features'/(r['key']+'.npz')) as f:
            z=f['hist'][-1].astype('f').flatten();future=f['future'].astype('f').reshape(7,2,-1);assert r['suite'] not in ('10','90')
        start.append(z);out.append(np.stack([(future[:,0]-z)@w,(future[:,1]-future[:,0])@w],axis=1))
    return np.array(start),np.array(out)


def fit(hdd):
    base=hdd/'dec28_servo';dst=base/'adaptive';study=hdd/'dec28_straight';rows=json.loads((study/'counterfactual/protocol.json').read_text())['rows']
    if (dst/'fit.json').exists():raise FileExistsError('Frozen adaptive source models already exist')
    with np.load(base/'forward.npz') as f:w=f['raw_metric_w']
    z,e=load(study,[r for r in rows if r['split']=='train'],w);v,t=load(study,[r for r in rows if r['split']=='validation'],w)
    assert (len(z),len(v))==(240,60);sd=1/z.std(0).clip(.03);ks=(4,16,64,240);templates={};errors=[]
    for k in ks:
        m=np.stack([e[nearby(s,z,sd,k)].mean(0) for s in v]);templates[k]=m;errors.append(float(np.mean((m-t)**2)))
    k=ks[int(np.argmin(errors))];m=templates[k];clip=float(np.quantile(np.linalg.norm(e-e.mean(0),axis=-1),.95))
    rates=(0.,.25,.5,.75,1.);loss=[];same=[];other=[]
    for eta in rates:
        err1=[];err2=[]
        for real,base_mu in zip(t,m):
            for a in range(7):
                fix=correction(real[a,0]-base_mu[a,0],a,eta,clip);pred=base_mu+(PHI@fix)[:,None,:]
                err1.append(np.square(pred[a,1]-real[a,1]).mean());others=np.arange(7)!=a
                err2.append(np.square(pred[others,0]-real[others,0]).mean())
        same.append(float(np.mean(err1)));other.append(float(np.mean(err2)))
    loss=(np.array(same)/same[0]+np.array(other)/other[0])/2;eta=rates[int(np.argmin(loss))]
    np.savez(dst/'jacobian.npz',starts=z,effects=e,sd=sd,transform=w,k=k,eta=eta,clip=clip)
    save(dst/'fit.json',dict(k_candidates=ks,neighbor_errors=errors,k=k,rates=rates,repeat_error=same,alternative_error=other,pooled=loss.tolist(),eta=eta,
                            residual_norm_95_source=clip,source_train=240,source_val=60,weights=sha(dst/'jacobian.npz'),
                            protocol=sha(dst/'protocol.json'),code=sha(Path(__file__)),runtime=sha(Path(__file__).with_name('adaptive.py'))))


if __name__=='__main__':fit(Path(sys.argv[1]))
