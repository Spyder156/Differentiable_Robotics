"""Replay a fixed paid-query ceiling using recorded goal-completion ticks for each whole task."""
import json
import numpy as np

from protocol import ROOT,digest,record
from grade import interval

CAPS=(10,20,30,40)


def evaluate(raw,tags,indices):
    table={t:{} for t in tags}
    for tag in tags:
        loc=raw[tag]
        for case in indices:
            with np.load(loc/(case+'.npz')) as z:
                calls=len(z['launch']);goal=int(z['success'])
                assert calls==int(z['issued']) and goal==int(z['clauses'][-1].all())
                table[tag][case]=(calls,goal)
    result={}
    for cap in CAPS:
        aggregate={}
        for tag,data in table.items():
            vals=np.array([data[k]for k in indices]);queries=vals[:,0];goals=vals[:,1]
            aggregate[tag]=dict(starts=len(indices),goals=int((goals*(queries<=cap)).sum()),
                            paid_queries=int(np.minimum(queries,cap).sum()),starts_requiring_another_query=int((queries>cap).sum()))
        effects={}
        for baseline in ('fixed10','true_direct','masked_turn','reciprocal_turn'):
            if baseline not in tags:continue
            delta=[];labels=[]
            for k in indices:
                n,g=table['true_turn'][k];m,h=table[baseline][k]
                delta.append(int(g and n<=cap)-int(h and m<=cap));labels.append(k.split('_i')[0])
            d=np.asarray(delta)
            effects[baseline]=dict(gains=int((d>0).sum()),losses=int((d<0).sum()),difference_pp=100*float(d.mean()),interval=interval(d,labels))
        result[cap]=dict(arms=aggregate,true_turn_vs=effects)
    return result


def run(root=ROOT):
    d=root/'mature';rep=root/'mature_replication';studies={}
    if(d/'verified.json').exists():
        if json.loads((d/'verified.json').read_text())['complete']:
            tags=('fixed10','true_turn','masked_turn','true_direct','masked_direct');raw={t:d/'native'/t for t in tags}
            ids=sorted(p.stem for p in raw['fixed10'].glob('*.npz'))
            studies['layout33']=dict(receipt=digest(d/'verified.json'),caps=evaluate(raw,tags,ids))
    if (rep/'verified.json').exists():
        s=json.loads((rep/'summary.json').read_text())
        if s['core_wave']==5:
            tags=['fixed10','true_turn','masked_turn','true_direct','masked_direct']
            if s['swap_wave']==5:tags.append('reciprocal_turn')
            raw={t:rep/('swap'if t=='reciprocal_turn'else'native')/t for t in tags}
            ids=sorted(p.stem for p in raw['fixed10'].glob('*.npz'))
            studies['fresh_two_layouts']=dict(receipt=digest(rep/'verified.json'),caps=evaluate(raw,tags,ids))
    record(root/'query_caps.json',dict(studies=studies,
        meaning='Secondary execution-budget diagnostic. Stop the recorded trajectory immediately before the first attempted query above the fixed cap. Every counted goal was physically reached within the paid allowance. A policy that could have eventually succeeded after the cap is counted as a timeout, and no unmeasured alternative action is assumed. This answers a different operational question from maximizing success with unrestricted free renewal. Caps fixed at 10,20,30,40. Original layout33 had already been scored when specified; the independent replication was in progress.'))
    return studies


if __name__=='__main__':run()
