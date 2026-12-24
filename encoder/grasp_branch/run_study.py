"""Train the prespecified candidate policies, then score independent data manifests."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from data import read_manifest, training_digest
from score import score_manifest
from train import fit


def configurations():
    for source in ('inertia','raw'):
        for method in ('geometry','value','detached'):
            yield source,method,'both'
        for method in ('geometry','value'):
            yield source,method,'vision'
    for method in ('geometry','value'):
        yield 'none',method,'proprio'


def run(args):
    root=args.root
    dataset=root/'dataset'
    train_file=dataset/'train.jsonl'
    digest=training_digest(read_manifest(train_file))
    for source,method,sensors in configurations():
        name=f'{source}_{method}_{sensors}'
        checkpoints=root/'models'/(name+'.pt')
        if args.stage in ('train','all'):
            if checkpoints.exists():
                info=torch.load(checkpoints,weights_only=True,map_location='cpu')['meta']
                if info['manifest_digest']!=digest or info['steps']!=args.steps or info['seeds']!=args.seeds:
                    raise ValueError(f'Different training provenance at {checkpoints}')
            else:
                fit(SimpleNamespace(manifest=train_file, dataset=dataset,features=root/'features',out=checkpoints,
                                    source=source,sensors=sensors,method=method,rank=24,steps=args.steps,
                                    seeds=args.seeds,device=args.device))
        if args.stage in ('score','all'):
            for split in args.splits:
                score_manifest(SimpleNamespace(model=checkpoints,manifest=dataset/f'{split}.jsonl',dataset=dataset,
                                               features=root/'features',out=root/'scores'/f'{name}_{split}.jsonl',
                                               split=None,device=args.device))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/grasp_branch'))
    p.add_argument('--stage',choices=['train','score','all'],default='all')
    p.add_argument('--steps',type=int,default=320);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    p.add_argument('--splits',nargs='+',default=['validation','test'])
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
