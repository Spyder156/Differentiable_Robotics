"""Train goal-matched policies and freeze prospective threshold decisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from data import read_manifest, training_digest
from train import fit
from score import score_manifest


def uniform_tie(key):
    return int.from_bytes(sha256(str(key).encode()).digest()[:8],'big')


def calibration(scores, budget):
    ordered=sorted(((float(r['score']),uniform_tie(r['id'])) for r in scores),reverse=True)
    n=round(len(ordered)*budget)
    if not 0<n<len(ordered):raise ValueError('Calibration cohort too small')
    lower=ordered[n-1]
    return dict(budget=budget, threshold=lower[0],tie=lower[1],n=len(ordered),k=n)


def choose(scores,cut):
    bound=(cut['threshold'],cut['tie'])
    return [dict(id=r['id'],score=r['score'],replan=(r['score'],uniform_tie(r['id']))>=bound) for r in scores]


def configs():
    for src in ['relation','inertia','raw']:
        for method in ['geometry','value']:
            yield src,method,'both'
    yield 'relation','detached','both'
    yield 'none','value','proprio'


def run(args):
    root=args.root;dataset=root/'dataset';models=root/'models';scores=root/'scores';decisions=root/'decisions'
    for p in [models,scores,decisions]:p.mkdir(parents=True,exist_ok=True)
    train_path=dataset/'train.jsonl'
    for src,method,sensors in configs():
        name=f'{src}_{method}_{sensors}'
        features=root/('tracks' if src=='relation' else 'features')
        model=models/(name+'.pt')
        if args.stage in ('fit','all'):
            if model.exists():
                meta=json.loads(model.with_suffix('.json').read_text())
                if meta['manifest_digest']!=training_digest(read_manifest(train_path)):raise ValueError('Training rows changed')
            else:
                fit(SimpleNamespace(manifest=train_path,dataset=dataset,features=features,out=model,
                        source=src,method=method,sensors=sensors,rank=24,steps=320,seeds=[11,22,33],device='cuda'))
        if args.stage=='fit':continue
        for split in ['validation','test']:
            score_manifest(SimpleNamespace(model=model,manifest=dataset/f'{split}.jsonl',dataset=dataset,
                features=features,out=scores/f'{name}_{split}.jsonl',split=None,device='cuda'))
        vals=read_manifest(scores/f'{name}_validation.jsonl')
        test=read_manifest(scores/f'{name}_test.jsonl')
        cuts=[calibration(vals,b) for b in (.25,.50,.75)]
        (decisions/f'{name}_thresholds.json').write_text(json.dumps(cuts,indent=2))
        for c in cuts:
            chosen=choose(test,c)
            path=decisions/f'{name}_b{round(100*c["budget"])}.jsonl';tmp=path.with_suffix('.part')
            tmp.write_text(''.join(json.dumps(r)+'\n' for r in chosen));tmp.replace(path)
        print('sealed',name,'test',len(test),'b50',sum(r['replan'] for r in choose(test,cuts[1])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--stage',choices=['fit','score','all'],default='all')
    run(p.parse_args())
