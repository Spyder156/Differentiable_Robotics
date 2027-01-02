"""Per-control, ready-to-act latency on the common rollout GPU and native starts."""
from pathlib import Path
import json
import numpy as np
from score import NATIVE


def summary(values):
    x=np.asarray(values,dtype=float)*1000
    if not len(x):return {'n':0}
    return dict(n=len(x),mean_ms=float(x.mean()),median_ms=float(np.median(x)),p90_ms=float(np.quantile(x,.9)),seconds=float(x.sum()/1000))


def main():
    reg=json.loads((NATIVE/'registration.json').read_text())
    order=[x['id'] for x in reg['cases']]
    groups={}
    for directory in sorted((NATIVE/'trials').glob('*/*')):
        if not (directory/'verified.json').exists() or not all((directory/(k+'.npz')).exists() for k in order):continue
        kept={case:[] for case in ('all','launch','carry','scored_carry','scored_launch','no_score_carry')}
        cold=None
        for cid in order:
            with np.load(directory/(cid+'.npz')) as d:
                t=d['time_s']; opening=np.zeros(len(t),bool);opening[d['open']]=True; scored=np.isfinite(d['score'])
                if cid==order[0]:
                    cold=dict(id=cid,first_ready_ms=float(t[0]*1000),first_score_ms=float(t[scored][0]*1000) if scored.any() else None,complete_case_seconds=float(t.sum()))
                    continue
                masks=dict(all=np.ones(len(t),bool),launch=opening,carry=~opening,scored_carry=scored&~opening,scored_launch=scored&opening,no_score_carry=~scored&~opening)
                for k,mask in masks.items():kept[k].extend(t[mask])
        groups[str(directory.relative_to(NATIVE/'trials'))]=dict(first_case=cold,warm={k:summary(v) for k,v in kept.items()})
    dst=NATIVE/'latency.json';tmp=dst.with_suffix('.tmp')
    tmp.write_text(json.dumps({'unit':'Wall time to materialized next native command, including Policy.step CPU preprocessing and conditionally synchronized GPU branches; simulator RPC, checkpoint loading and logging omitted. First complete case per snapshot excluded from warm rates. The first query measures first-use latency including compilation where uncached, without attributing its entire duration to compilation.', 'arms':groups},indent=2));tmp.replace(dst)


if __name__=='__main__':main()
