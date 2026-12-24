"""Diagnostic free scalar gate with the geometric policy's exact ranking loss."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from data import read_manifest
from score import score_manifest
from train import fit
from twin_gate import calibration, choose


def run(base):
    # Keep files separate from the previously sealed primary experiment artifacts.
    for suite,source in [('native','inertia'),('twin','inertia'),('twin','relation')]:
        dataset=base/'dataset' if suite=='native' else base/'identity'
        root=base if suite=='native' else dataset
        out=root/'matched_ranking';out.mkdir(exist_ok=True)
        features=root/('tracks' if source=='relation' else 'features')
        name=f'{source}_ranked_both';model=out/f'{name}.pt'
        fit(SimpleNamespace(manifest=dataset/'train.jsonl',dataset=dataset,features=features,out=model,
                source=source,method='ranked',sensors='both',rank=24,steps=320,seeds=[11,22,33],device='cuda'))
        scores={}
        for split in ('validation','test'):
            path=out/f'{name}_{split}.jsonl'
            score_manifest(SimpleNamespace(model=model,manifest=dataset/f'{split}.jsonl',dataset=dataset,
                    features=features,out=path,split=None,device='cuda'))
            scores[split]=read_manifest(path)
        cut=calibration(scores['validation'],.5)
        (out/f'{name}_threshold.json').write_text(json.dumps(cut,indent=2))
        path=out/f'{name}_b50.jsonl';tmp=path.with_suffix('.part')
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in choose(scores['test'],cut)));tmp.replace(path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path)
    run(p.parse_args().base)
