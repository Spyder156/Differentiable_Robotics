"""Preregister twelve new instructions before any new motor reaches their native scene."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(catalog, where):
    raw=catalog/'protocol.json';lang=catalog/'new_language.npz'
    rows=json.loads(raw.read_text())['instructions']
    buckets={}
    for i,r in enumerate(rows):
        group=r['scene'].split('_SCENE')[0]
        buckets.setdefault(group,[]).append(dict(**r,clip_index=i))
    ordered=sorted(buckets)
    selected=[]
    while len(selected)<12:
        for group in ordered:
            if buckets[group] and len(selected)<12:selected.append(buckets[group].pop(0))
    with np.load(lang) as f:
        ids=[r['clip_index'] for r in selected]
        if list(f['sentences'][ids])!=[r['instruction'] for r in selected]:raise ValueError('Language row mismatch')
        where.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(where/'language.npz',tokens=f['tokens'][ids],mask=f['mask'][ids])
    spec=dict(original=sha(raw),language=sha(where/'language.npz'),instructions=selected,init=23,seeds=[11,22],
              reps=['dino','predictive','straight'],clocks=['fixed','signed','direct'],
              endpoint='216 physical paths; terminal native success on 12 previously unseen LIBERO-90 instructions. Shared native init 23; single physical start per instruction and seed. Exact two plan calls per completed 20 ticks.',
              selection='First 12 entries in rank-preserving cyclic round-robin over sorted room families, original independent full_transfer catalog. No outcome used.')
    (where/'protocol.json').write_text(json.dumps(spec,indent=2))


def deploy(port):
    import torch
    from native_engine import Assets,Native
    from train_actor import ROOT,digest
    import time
    reg=ROOT/'transfer';p=reg/'protocol.json';spec=json.loads(p.read_text())
    if spec['language']!=sha(reg/'language.npz'):raise ValueError('Changed language vectors')
    with np.load(reg/'language.npz') as x:words=torch.from_numpy(((x['tokens']*x['mask'][...,None]).sum(1)/x['mask'].sum(1)[:,None]).astype('float32')).cuda()
    clean=lambda s:re.sub('[^a-z0-9 ]','',s.lower()).strip()
    cases=[('90',r['task'],spec['init']) for r in spec['instructions']]
    names={clean(r['instruction']):i for i,r in enumerate(spec['instructions'])}
    native=Native(ROOT,port)
    try:
        for seed in spec['seeds']:
            for rep in spec['reps']:
                tag=f'{rep}_{seed}'
                while not (ROOT/'native'/(tag+'.complete')).exists():time.sleep(10)
                b=Assets(ROOT,rep,seed);b.lang=words;b.vision.task_id=lambda text:names[clean(text)]
                spec_hash=hashlib.sha256((b.spec_hash+sha(p)+sha(Path(__file__))).encode()).hexdigest()
                b.spec_hash=spec_hash
                for kind in spec['clocks']:
                    gate,th,h=b.clock(kind,'episodic')
                    native.run(b,kind,gate,th,h,cases,ROOT/'native/transfer'/(tag+'_'+kind))
    finally:native.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--select',type=Path);p.add_argument('--out',type=Path);p.add_argument('--port',type=int,default=18730);a=p.parse_args()
    if a.select:select(a.select,a.out)
    else:deploy(a.port)
