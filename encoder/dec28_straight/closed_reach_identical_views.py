"""Summarize camera-plane agreement before the first policy action can diverge."""
import argparse
import json
from pathlib import Path
import numpy as np


def main(out):
    rows=json.loads((out/'geometry/decisions.json').read_text())
    tasks=sorted({r['task'] for r in rows})
    draws=np.random.default_rng(594821).integers(len(tasks),size=(10000,len(tasks)))
    summary={}
    for group,subset in [('first',[r for r in rows if r['stage']==0]),('all',rows)]:
        summary[group]={}
        for field in ('explained','command_cosine','goal_cosine'):
            by={}
            for enc in ('dino','inertia'):
                by[enc]=np.array([np.mean([r[field] for r in subset if r['encoder']==enc and r['task']==t and r[field] is not None]) for t in tasks])
            diff=by['inertia']-by['dino']
            summary[group][field]=dict(dino=float(by['dino'].mean()),inertia=float(by['inertia'].mean()),delta=float(diff.mean()),
                 interval=np.quantile(diff[draws].mean(1),[.025,.975]).tolist(),per_task=diff.tolist())
    (out/'geometry/paired.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)

