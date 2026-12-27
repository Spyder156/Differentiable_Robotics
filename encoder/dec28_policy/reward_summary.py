from collections import defaultdict
import json
from audit import PARTS,SUITES,contrast,read_trial,summarize


def integrate(root,summary,individuals):
    from reward_pairs import integrate as audit_pairs
    audit_pairs(root,summary)
    groups=defaultdict(list)
    for p in sorted((root/'native/reward').glob('*/*.npz')):
        method,seed,mode=p.parent.name.split('_')
        row=read_trial(p);tag=method+'_'+mode;groups[tag].append(row)
        individuals.append(dict(collection='reward',tag=tag,**{k:v for k,v in row.items() if k not in ('phase','file')}))
    expected=[(s,t,i,seed) for s in SUITES for t in (3,8) for i in (19,44) for seed in (11,22)]
    summary['counts']['reward']=sum(map(len,groups.values()));summary['planned']['reward']=320
    for tag,rows in groups.items():summary['outcomes']['reward/'+tag]={g:summarize([r for r in rows if r['suite'] in suites]) for g,suites in PARTS.items()}
    pairs=[(m+'_learned',m+'_fixed') for m in ('prior','full','blocked','clock','motor')]
    pairs.extend((a+'_'+c,b+'_'+c) for a,b in [('full','blocked'),('full','motor'),('full','clock'),('full','prior'),('clock','prior'),('motor','prior'),('blocked','prior')] for c in ('learned','fixed'))
    for a,b in pairs:summary['contrasts'].append(dict(collection='reward',first=a,second=b,results={g:contrast(groups[a],groups[b],expected,g) for g in PARTS}))
    summary['terminal_numeric']={p.stem:json.loads(p.read_text()) for p in sorted((root/'reward').glob('numeric_*.json'))}
    summary['terminal_fits']={p.stem:json.loads(p.read_text()) for p in sorted((root/'reward/models').glob('*.json'))}
