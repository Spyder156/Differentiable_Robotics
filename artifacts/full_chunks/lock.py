"""Seal native controller weights, deployment code and allowed test cohorts."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def seal(a):
    root=a.root.absolute();base=root.parent
    protocol=root/'protocol'
    if not re.fullmatch('[a-zA-Z0-9_-]+',a.model):raise ValueError('Invalid native condition name')
    anchor=base/'tokenizer5/tok7_lang_fixed10'
    code=root/'code'
    files=[*(anchor/n for n in ('model.pt','policy.pt','norm.npz','log.json')),base/'text_clip.npz',base/'tasks.json',
           *(code/n for n in ('native_anchor.py','native_lock.py','rollout.py','sim_client.py','sim_server.py')),protocol/'PROTOCOL.md',Path('/workspace/encoder/tokenizer_train5.py'),*a.source]
    if a.kind=='learned':files.extend([code/'multichunk.py',code/'anchor.py'])
    dirs=protocol/'locks';dirs.mkdir(exist_ok=True,parents=True)
    target=dirs/(a.model+'.json');weights=a.weights.absolute()
    record=dict(model=a.model,seed=a.seed,kind=a.kind,schedule=a.schedule,token=a.token,
               weights=str(weights),weights_sha256=sha(weights),inference_vision_batch=False,frame_stride=8,
               source_sha256={str(p.absolute()):sha(p) for p in sorted(set(files))},
               manifest_sha256s=[sha(protocol/(name+'.jsonl')) for name in ('wave1','wave2','wave3','pilot','test',*(f'wave{k}_{d}' for k in (1,2,3) for d in ('a','b')))],
               registration_sha256=sha(protocol/'cohorts.json'))
    if getattr(a,'manifests',None):
        record['manifest_sha256s']=[sha(p) for p in a.manifests]
    if getattr(a,'inertia',False):
        record['inertia']=True
        record['mask_inertia']=bool(a.mask_inertia)
    if target.exists():
        old=json.loads(target.read_text());old.pop('sealed_utc',None)
        if old!=record:raise ValueError('Condition is already sealed with different artifacts: '+a.model)
        return target
    record['sealed_utc']=datetime.now(timezone.utc).isoformat()
    payload=(json.dumps(record,sort_keys=True,indent=2)+'\n').encode()
    # Exclusive creation prevents independently launched jobs from replacing a lock.
    with target.open('xb') as f:f.write(payload)
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'))
    p.add_argument('--model',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--kind',choices=('anchor','learned'),required=True)
    p.add_argument('--schedule',required=True);p.add_argument('--token',choices=('normal','zero','previous'),default='normal');p.add_argument('--source',type=Path,action='append',default=[])
    print(seal(p.parse_args()))
