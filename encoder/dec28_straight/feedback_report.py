"""Paired instruction-level uncertainty for reobserving an actual intermediate camera."""
import argparse,json
from pathlib import Path
import numpy as np
from secondary_summary import stats


def run(root):
    data=json.loads((root/'feedback/results.json').read_text());d=data['results'];summary={}
    for arm in ['demo_only','factual','unpaired','paired']:
        records=[d[f'{arm}_{s}'] for s in [11,22,33]];av={}
        for k in ['open','reobserve']:
            x=np.stack([np.array([np.mean([r[k] for r in rs if r['task']==t],0) for t in range(10)]) for rs in records]);av[k]=x.mean(0)
        delta=av['reobserve']-av['open']
        summary[arm]=dict(open=stats(av['open']),reobserve=stats(av['reobserve']),paired_delta=stats(delta),changed_fraction=float(np.mean([r['changed']/42 for rs in records for r in rs])))
    (root/'feedback/summary.json').write_text(json.dumps(dict(columns=data['columns'],models=summary),indent=2));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

