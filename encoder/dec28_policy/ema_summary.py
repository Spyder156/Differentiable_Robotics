from collections import defaultdict
import json
from audit import PARTS,SUITES,SEEDS,read_trial,summarize,contrast


def integrate(root,result,individuals,modes,expected):
    records=[]
    for p in sorted((root/'native/ema').glob('*/*.npz')):
        r=read_trial(p);records.append(r)
        individuals.append(dict(collection='ema',tag='ema_fixed',**{k:v for k,v in r.items() if k not in ('phase','file')}))
    result['counts']['ema']=len(records);result['planned']['ema']=96
    result['ema_fits']={p.stem:json.loads(p.read_text()) for p in sorted((root/'ema/models').glob('*.json'))}
    if records:result['outcomes']['ema/ema_fixed']={g:summarize([r for r in records if r['suite'] in suites]) for g,suites in PARTS.items()}
    for rep in ('dino','predictive','straight'):
        other=rep+'_fixed';res={g:contrast(records,modes['test',other],expected['test'],g) for g in PARTS}
        result['contrasts'].append(dict(collection='ema',first='ema_fixed',second=other,results=res))
