"""Audit a fivefold training intervention with paired task, initialization, seed, GPU and cadence."""
import json
import hashlib
from itertools import product
from pathlib import Path
import sys
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def build(root,original):
    expected={(su,t,i,s) for su in ('spatial','object') for t in (0,4) for i in (7,36) for s in (11,22)}
    data={};starts={};raw={};fit={}
    for f in (root/'rows').glob('*.npz'):
        with np.load(f) as a:
            m=str(a['mode']);size,name,cadence=m.split('_');k=(str(a['suite']),int(a['task']),int(a['init']),int(a['seed']))
            case=k[:3];fingerprint=(str(a['camera_digest']),str(a['start_digest']))
            if k not in expected or starts.setdefault(case,fingerprint)!=fingerprint:raise ValueError('Unpaired case')
            n=int(a['steps']);calls=a['calls']
            if not np.array_equal(calls,np.arange(0,n,1 if cadence=='ensemble' else 10)):raise ValueError('Budget mismatch')
            if a['actions'].shape!=(n,7) or not np.isfinite(a['actions']).all() or a['times'][0]!=0 or a['times'][-1]!=n:raise ValueError('Lost action or camera data')
            weight=(original if size=='short' else root)/'models'/f'{name}_{k[-1]}.pt'
            receipt=json.loads(weight.with_suffix('.json').read_text())
            if receipt['model']!=str(a['model_sha256']):raise ValueError('Changed eligible model')
            fit[f'{size}_{name}_{k[-1]}']=receipt;data.setdefault(m,{})[k]=(int(a['success']),n,len(calls))
            raw[f.name]=digest(f)
    if len(raw)!=176:
        print(len(raw),'of 176',flush=True);return
    if len(data)!=11 or any(set(v)!=expected for v in data.values()):raise ValueError('Missing paired cohort')
    summary={}
    for m,bank in data.items():
        vals=np.array(list(bank.values()))
        summary[m]=dict(success=int(vals[:,0].sum()),n=len(vals),success_by_seed=[sum(v[0] for k,v in bank.items() if k[-1]==s) for s in (11,22)],applied=int(vals[:,1].sum()),planner_calls=int(vals[:,2].sum()))
    pairs=[('long_'+q,'short_'+q) for q in ['act_fixed10','act_ensemble','hybrid_fixed10','hybrid_ensemble','destination_fixed10']]
    pairs+=[('long_destdrop_fixed10','long_destination_fixed10'),('long_hybrid_fixed10','long_act_fixed10'),('long_hybrid_ensemble','long_act_ensemble')]
    contrasts={}
    for l,r in pairs:
        x=np.array([data[l][k][0]-data[r][k][0] for k in sorted(expected)]).reshape(4,2,2)
        agg=x.sum((1,2));rg=np.random.default_rng(122712);sims=[]
        for _ in range(4000):
            tasks=np.r_[rg.integers(0,2,2),rg.integers(2,4,2)]
            sims.append(x[tasks[:,None,None],rg.integers(0,2,(4,2,1)),rg.integers(0,2,(1,1,2))].mean())
        contrasts[l+' vs '+r]=dict(delta=float(x.mean()),wins=int((x>0).sum()),losses=int((x<0).sum()),ties=int((x==0).sum()),bootstrap95=np.quantile(sims,[.025,.975]).tolist(),task_sign_flip_p=float(np.mean([abs(np.dot(agg,sign))>=abs(agg.sum()) for sign in product((-1,1),repeat=4)])))
    result=dict(training_updates=[1800,9000],exposure=[115200,576000],source_demos=1183,validation_demos=131,unseen_demos=379,arms=summary,paired=contrasts,fit=fit);(root/'results.json').write_text(json.dumps(result,indent=2))
    (root/'native-checksums.json').write_text(json.dumps(raw,indent=2));print(summary,flush=True)

if __name__=='__main__':build(*map(Path,sys.argv[1:]))
