"""Evaluate already-sealed gates with physically executed camera-targeted refreshes."""
import argparse
import json
from pathlib import Path

from evaluate import analyze, digest, indexed, read_rows, write_json, write_rows
from visuals import build


def join(args):
    root=args.root.resolve()
    primary=root/'evaluation'
    original=json.loads((primary/'lock/freeze.json').read_text())
    lock=json.loads(args.target_lock.read_text())
    if not args.target_lock.is_file() or not lock:raise ValueError('Missing target lock')
    by_id=indexed(read_rows(root/'dataset/test.jsonl'))
    correct={}
    for bit,folder in [(False,primary/'native'),(True,args.native)]:
        for path in sorted((folder/'rows').glob('*.json')):
            r=json.loads(path.read_text())
            if r['replan']!=bit:continue
            key=str(r['id']),bit
            if key in correct:raise ValueError(f'Multiple actions for {key} in {folder}')
            if not r.get('verified_fork') or r.get('steps',0)<1:raise ValueError(f'Unverified branch for {key}')
            frames=(folder/r['frames_path']).resolve()
            if not frames.is_file():raise ValueError(f'Missing native images for {key}')
            correct[key]={**r,'frames_path':str(frames.relative_to(root))}
    if set(correct)!={(i,b) for i in by_id for b in (False,True)}:
        raise ValueError(f'Camera-target native outcomes incomplete ({len(correct)} rows)')
    dst=args.out;dst.mkdir(parents=True,exist_ok=True)
    combined=dst/'native_outcomes.jsonl';write_rows(combined,[correct[k] for k in sorted(correct)])
    analyze(argparse.Namespace(lock=primary/'lock',outcomes=combined,out=dst/'analysis'))
    build(argparse.Namespace(dataset=root/'dataset',test=root/'dataset/test.jsonl',outcomes=combined,frames_root=root,
             lock=primary/'lock',analysis=dst/'analysis',out=dst/'report',per_stratum=3,executor=args.executor))
    write_json(dst/'provenance.json',dict(target_lock_sha256=digest(args.target_lock),gate_ledger_sha256=original['decisions_sha256'],
              target_lock_path=str(args.target_lock),combined_sha256=digest(combined)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/workspace/aktok/grasp_branch'))
    p.add_argument('--target-lock',type=Path,required=True);p.add_argument('--native',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--executor',required=True);join(p.parse_args())
