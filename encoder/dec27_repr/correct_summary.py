"""Compare every correction on identical full expert histories without expert commands."""
import argparse,json
from pathlib import Path
import numpy as np


def run(root):
    d=root/'correction';scores={}
    for arm in ('raw_pooled_128','raw_transfer_128','inertia_transfer_128'):
        for mode in ('original_self_fed','no_previous','own_previous'):
            vals=[]
            for seed in (11,22,33):
                rows=np.array(json.loads((d/mode/(arm+'_'+str(seed)+'.json')).read_text())['rows'])
                vals.append([rows[rows[:,1]==t,3:].mean() for t in np.unique(rows[:,1])])
            scores[arm+'_'+mode]=np.array(vals)
    ix=np.random.default_rng(261227).integers(0,10,(10000,10))
    def stat(a):
        x=a.mean(0);return dict(mean=x.mean(),task95=np.percentile(x[ix].mean(1),[2.5,97.5]).tolist(),task_means=x.tolist())
    cont={}
    for mode in ['no_previous','own_previous']:
        for a,b in [('inertia_transfer_128','raw_transfer_128'),('raw_transfer_128','raw_pooled_128')]:
            cont[mode+'_'+a+'_minus_'+b]=stat(scores[a+'_'+mode]-scores[b+'_'+mode])
    for arm in ('raw_pooled_128','raw_transfer_128','inertia_transfer_128'):
        for a,b in [('own_previous','no_previous'),('own_previous','original_self_fed'),('no_previous','original_self_fed')]:
            cont[arm+'_'+a+'_minus_'+b]=stat(scores[arm+'_'+a]-scores[arm+'_'+b])
    (d/'summary.json').write_text(json.dumps(dict(scores={k:stat(v) for k,v in scores.items()},contrasts=cont),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

