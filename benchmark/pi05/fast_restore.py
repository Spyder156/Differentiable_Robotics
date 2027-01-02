"""Materialize verified raw buffers on this worker for repeated, exact inference reloads."""
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

import checkpoint
from pilot_data import write


original_save=checkpoint.save
original_load=checkpoint.load_into


def folder(root, snapshot):
    return Path(root)/'serving_cache'/snapshot.parent.name/snapshot.name


def save(params,out,root,seed,step,meta,details):
    if step:
        dest=folder(root,out);dest.mkdir(parents=True,exist_ok=True)
        hashes={}
        for name,v in checkpoint.named(params.to_pure_dict())[0]:
            raw=checkpoint.as_bytes(v);spec=meta[name];current=hashlib.sha256(raw).hexdigest();hashes[name]=current
            if current!=spec['sha256']:
                p=dest/spec['name'];tmp=p.with_suffix('.partial')
                with tmp.open('wb') as f:raw.tofile(f)
                tmp.replace(p)
        write(dest/'verified.json',dict(leaves=hashes,step=step,mode=out.parent.name))
    original_save(params,out,root,seed,step,meta,details)


def load(params,root,snapshot,receipt=None):
    d=json.loads((snapshot/'receipt.json').read_text()) if receipt is None else receipt
    cache=folder(root,snapshot)
    if not (cache/'verified.json').exists():return original_load(params,root,snapshot,d)
    marker=json.loads((cache/'verified.json').read_text())
    assert marker['step']==d['step'] and marker['mode']==d['mode']
    initial=Path(root)/'outputs/random'/f"s{d['seed']}/arrays"
    pairs,structure=checkpoint.named(params.to_pure_dict());leaves=[]
    for name,v in pairs:
        spec=d['leaves'][name];expected=spec['final_sha256']
        assert marker['leaves'][name]==expected
        path=(cache if spec['sha256']!=expected else initial)/spec['name']
        raw=np.memmap(path,dtype=np.uint8,mode='r')
        assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==expected,(name,str(path))
        leaves.append(jax.device_put(raw.view(str(v.dtype)).reshape(v.shape)))
    params.replace_by_pure_dict(jax.tree.unflatten(structure,leaves))
    return params
