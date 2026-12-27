"""Isolate gradient and timing interventions after complete paired physical trials."""
import json
from collections import defaultdict
from audit import PARTS,SUITES,contrast,key,read_trial,summarize


def integrate(root,summary,individuals):
    if not (root/'joint').exists():return
    groups=defaultdict(list)
    for p in sorted((root/'native/joint').glob('*/*.npz')):
        method,seed,mode=p.parent.name.split('_')
        r=read_trial(p);tag=f'{method}_{mode}';groups[tag].append(r)
        individuals.append(dict(collection='joint',tag=tag,**{k:v for k,v in r.items() if k not in ('phase','file')}))
    expected=[(s,t,i,seed) for s in SUITES for t in (1,4) for i in (6,29) for seed in (11,22,33)]
    summary['counts']['joint']=sum(map(len,groups.values()));summary['planned']['joint']=384
    for tag,rows in groups.items():
        summary['outcomes']['joint/'+tag]={g:summarize([r for r in rows if r['suite'] in suites]) for g,suites in PARTS.items()}
    pairs=[(m+'_learned',m+'_fixed') for m in ('prior','joint','stopped','direct')]
    pairs.extend((a+'_'+c,b+'_'+c) for a,b in [('joint','stopped'),('joint','direct'),('joint','prior'),('stopped','prior'),('direct','prior')] for c in ('learned','fixed'))
    for a,b in pairs:
        summary['contrasts'].append(dict(collection='joint',first=a,second=b,results={g:contrast(groups[a],groups[b],expected,g) for g in PARTS}))
    summary['joint_fits']={p.stem:json.loads(p.read_text()) for p in sorted((root/'joint').glob('*.json'))}
