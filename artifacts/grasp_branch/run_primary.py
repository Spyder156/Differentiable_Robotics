"""Freeze twelve predeclared ensembles, execute paired native actions, and build the portable report."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluate import freeze, analyze, read_rows, write_rows, digest
from visuals import build


ROOT=Path('/workspace/aktok/grasp_branch')
MODELS=[f'{source}_{family}_both' for source in ('inertia','raw') for family in ('geometry','value','detached')]
MODELS += [f'{source}_{family}_vision' for source in ('inertia','raw') for family in ('geometry','value')]
MODELS += ['none_geometry_proprio','none_value_proprio']


def main(args):
    root=args.root
    dst=root/'evaluation'
    dataset=root/'dataset'
    dst.mkdir(exist_ok=True)
    frozen=dst/'lock'
    if args.stage=='freeze':
        if (frozen/'freeze.json').exists():return
        scores=root/'scores'
        def spec(split):
            return [f'{name}={scores}/{name}_{split}.jsonl' for name in MODELS]
        for split,count in [('train',240),('validation',64),('test',96)]:
            if len(read_rows(dataset/f'{split}.jsonl'))!=count:
                raise RuntimeError(f'{split} prefix generation incomplete')
        freeze(argparse.Namespace(out=frozen,train=dataset/'train.jsonl',calibration=dataset/'validation.jsonl',
            test=dataset/'test.jsonl',dataset=dataset,checkpoint=[f'{name}={root}/models/{name}.pt' for name in MODELS],
            calibration_score=spec('validation'),test_score=spec('test'),budgets=[.25,.5,.75]))
        return
    lock=json.loads((frozen/'freeze.json').read_text())
    if digest(frozen/'native_actions.jsonl')!=lock['actions_sha256']:
        raise ValueError('Native launch list no longer matches preregistration')
    if args.stage=='execute':
        if args.target_lock and not args.target_lock.is_file():
            raise RuntimeError('Prospective visual-target predictions have not been sealed')
        (dst/'logs').mkdir(exist_ok=True)
        with (dst/'native.lock').open('a') as owner:
            fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
            workers=[]
            try:
                for shard in range(args.shards):
                    log=(dst/'logs'/f'native_{shard}.log').open('a')
                    command=['/workspace/sim/venv/bin/python','-u',str(root/'code/generate.py'),
                             '--root',str(dataset),'--choices',str(frozen/'native_actions.jsonl'),'--out',str(dst/'native'),
                             '--shard',str(shard),'--shards',str(args.shards)]
                    workers.append((subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                                    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}),log))
                codes=[p.wait() for p,_ in workers]
                if any(codes):raise RuntimeError(f'Native worker failure {codes}')
            finally:
                for p,log in workers:
                    if p.poll() is None:p.terminate()
                    log.close()
        return
    rows=[json.loads(f.read_text()) for f in sorted((dst/'native/rows').glob('*.json'))]
    if any(r.get('retry_xy') is not None or r.get('steps',0)<1 or len(r.get('verified_fork',''))!=64 for r in rows):
        raise ValueError('Executor branch or native replay verification mismatch')
    write_rows(dst/'native_outcomes.jsonl',rows)
    analyze(argparse.Namespace(lock=frozen,outcomes=dst/'native_outcomes.jsonl',out=dst/'analysis'))
    build(argparse.Namespace(dataset=dataset,test=dataset/'test.jsonl',outcomes=dst/'native_outcomes.jsonl',frames_root=dst/'native',
            lock=frozen,analysis=dst/'analysis',out=dst/'report',per_stratum=3,
            executor='Both branches execute the same scripted mug-to-plate controller. A refresh calls the corrective grasp using the simulator’s true mug pose. The gate sees sensors only. This measures routing with a competent corrective executor.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['freeze','execute','report'])
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--target-lock',type=Path)
    p.add_argument('--shards',type=int,default=6);main(p.parse_args())
