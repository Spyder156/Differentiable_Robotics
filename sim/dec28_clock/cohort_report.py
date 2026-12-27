"""Summarize exact physical outcome pairs for additional native deployment cohorts."""
import argparse
import json
from pathlib import Path
import numpy as np


def paired(rows,methods,comparison):
    keys=sorted(rows);groups=sorted({(k[0],k[1]) for k in keys})
    arr={}
    for method in methods:
        arr[method]=np.array([rows[k][method] for k in keys])
    summary={m:dict(solves=int(v[:,0].sum()),n=len(v),calls=int(v[:,1].sum()),controls=int(v[:,2].sum())) for m,v in arr.items()}
    contrast={}
    if keys:
        rng=np.random.default_rng(891);boot=rng.integers(len(groups),size=(12000,len(groups)))
        for a,b in comparison:
            d=arr[a][:,0]-arr[b][:,0]
            clusters=np.array([d[[k[:2]==g for k in keys]].mean() for g in groups])
            contrast[a+'_minus_'+b]=dict(delta=float(d.mean()),a_only=int((d>0).sum()),b_only=int((d<0).sum()),
                                          cluster_interval=np.quantile(clusters[boot].mean(1),[.025,.975]).tolist())
    return dict(rates=summary,paired=contrast,tasks=len(groups),starts=len(keys))


def live(root,fusion):
    prefix='fusion_live' if fusion else 'live'
    spec=json.loads((root/(prefix+'_protocol.json')).read_text())
    cases=spec['cases'] if fusion else spec['roster'];methods=spec['modes'] if fusion else spec['variants'];folder=root/prefix
    cmp=[('fusion_signed','signed'),('fusion_direct','direct'),('fusion_signed','fusion_direct'),('fusion_signed','plan_only')] if fusion else [('signed','direct'),('forecast_signed','forecast_direct'),('signed','fixed6'),('signed','geo')]
    strata={};allrows={}
    for cond in ('none','shift'):
        rows={}
        for c in cases:
            key=(c['suite'],c['task'],c['init'],cond);name='{suite}_t{task:02}_i{init:02}'.format(**c)
            sig=set();rs={}
            for m in methods:
                with np.load(folder/(name+'_'+cond+'_'+m+'.npz')) as f:
                    sig.add((str(f['initial']),str(f['frame'])))
                    q=f['cuts'];n=int(f['steps'])
                    for tick in range(0,n-11,12):assert ((q>=tick)&(q<tick+12)).sum()==2
                    rs[m]=(int(f['success']),len(q),n)
            if len(sig)!=1:raise ValueError(('Different initial state',name))
            rows[key]=rs
        strata[cond]=paired(rows,methods,cmp);allrows.update(rows)
    strata['all']=paired(allrows,methods,cmp);return strata


def broad(root):
    s=json.loads((root/'broad_protocol.json').read_text());p=json.loads((root/'broad_selected.json').read_text())
    result={};pooled={}
    for name,ts in p['selected'].items():
        if not ts:result[name]=dict(n=0);continue
        methods=s['methods']+(s['extremes'] if name=='middle' else [])
        rows={}
        for t in ts:
            for i in s['test_inits']:
                sig=set();rs={}
                for m in methods:
                    file=root/'broad_test'/f'90_t{t:02}_i{i:02}_{m}.npz'
                    with np.load(file) as f:
                        sig.add((str(f['digest']),str(f['camera'])));n=int(f['steps']);q=f['cuts']
                        rs[m]=(int(f['success']),len(q),n)
                if len(sig)!=1:raise ValueError((t,i))
                rows[('90',t,i)]=rs
        cmp=[('geo','cadence'),('budget_geo','fixed8'),('geo','draw')]+([('fixed2','fixed10')] if name=='middle' else [])
        result[name]=paired(rows,methods,cmp)
        pooled.update(rows)
    shared=s['methods']
    result['selected_all']=paired(pooled,shared,[('geo','fixed8'),('geo','cadence'),('geo','draw'),('budget_geo','fixed8')])
    return result


def main(root):
    for phase,fn in [('live',lambda:live(root,False)),('fusion_live',lambda:live(root,True)),('broad',lambda:broad(root))]:
        dest=root/(phase+'_report.json')
        if not (root/(phase+'.complete')).is_file():continue
        if dest.is_file() and (phase!='broad' or 'selected_all' in json.loads(dest.read_text())):continue
        tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(fn(),indent=2,allow_nan=False));tmp.replace(dest)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);main(ap.parse_args().root)
