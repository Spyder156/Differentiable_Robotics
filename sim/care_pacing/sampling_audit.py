"""Verify the actual source draws consumed by each deployed, equal-update checkpoint."""
import hashlib
import json
import numpy as np
from register import ROOT,SEEDS,seal,sha
from fit import load,CHECKS


def main():
    _,g,_,ids,meta=load('fit');informative=np.ptp(g,axis=1)>0
    model=json.loads((ROOT/'fit.json').read_text());rows={}
    for seed in SEEDS:
        quant=np.random.default_rng(seed).random((max(CHECKS),32))
        for m in ('uniform','weighted'):
            tag=m+str(seed);s=model['heads'][tag];steps=s['selected']['step']
            w=np.ones(len(g))if m=='uniform'else 1+4*np.ptp(g,axis=1)
            pick=np.searchsorted(np.cumsum(w)/w.sum(),quant)
            assert hashlib.sha256(pick.tobytes()).hexdigest()==s['draws_sha256']
            local=pick[:steps]
            rows[tag]=dict(updates=steps,B=32,examples_seen=local.size,distinct_source_rows=len(np.unique(local)),
                 informative_draws=int(informative[local].sum()),informative_fraction=float(informative[local].mean()),
                 fit_count=len(ids),fit_informative=int(informative.sum()),initial=s['initial'])
        a,b=rows['uniform'+str(seed)],rows['weighted'+str(seed)]
        assert a['updates']==b['updates']and a['examples_seen']==b['examples_seen']and a['initial']==b['initial']
    seal(ROOT/'deployed_sampling_budget.json',dict(rows=rows,source=meta,common_depth=sha(ROOT/'equal_update_protocol.json')))

if __name__=='__main__':main()
