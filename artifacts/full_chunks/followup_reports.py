"""Publish the separately motivated native credit and optional encoder-transfer studies."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

from analyze import analyze,read
from evidence import report
from monitor import write


def produce(root):
    plans=[('credit','credit',{'credited':'credit_credited_s11','suppressed':'credit_suppressed_s11','fixed':'credit_fixed_s11','analytic':'credit_previous_command_s11'},
      {'credited_minus_suppressed':['credited','suppressed'],'credited_minus_analytic':['credited','analytic'],'suppressed_minus_fixed':['suppressed','fixed']}),
      ('frame_transfer','frame_transfer',{s+'_'+m:f'frame_{s}_{m}_s11_quota40' for s in ('relation','pca_anchor') for m in ('geometry','free')},
      {'relation_minus_pca_geometry':['relation_geometry','pca_anchor_geometry'],'relation_minus_pca_free':['relation_free','pca_anchor_free'],
       'geometric_minus_free_relation':['relation_geometry','relation_free'],'geometric_minus_free_pca':['pca_anchor_geometry','pca_anchor_free']})]
    done=0
    for sub,tag,arms,comparisons in plans:
        folder=root/'analysis'/tag
        manifest=root/'protocol'/sub/'test.jsonl'
        if not manifest.is_file():continue
        keys=[f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}.json" for r in read(manifest)]
        counts={n:sum((root/'native/test'/n/'rows'/k).is_file() for k in keys) for n in arms.values()}
        write(folder/'coverage.json',dict(required=len(keys),recorded=counts))
        if min(counts.values())!=len(keys):continue
        summary=folder/'outcomes.json';plan=folder/'comparison.json'
        if not summary.exists():
            write(plan,dict(arms={k:{'11':v} for k,v in arms.items()},comparisons=comparisons))
            analyze(SimpleNamespace(root=root,manifest=manifest,plan=plan,out=summary,verify_traces=True))
        if not (folder/'native-rollouts.html').exists():
            pair=next(iter(comparisons.values()))
            report(SimpleNamespace(root=root,manifest=manifest,out=folder,first=arms[pair[0]],second=arms[pair[1]]))
        done+=1
    return done==len(plans)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--once',action='store_true');a=p.parse_args()
    while not produce(a.root):
        if a.once:break
        time.sleep(80)
