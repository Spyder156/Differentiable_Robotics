"""Lossless checked XOR snapshots of trainable parameters against their random initialization."""
import hashlib
import json
from pathlib import Path
import zlib

import jax
import jax.numpy as jnp
import numpy as np

from pilot_data import write

BLOCK=8<<20


def named(tree):
    pairs,structure=jax.tree_util.tree_flatten_with_path(tree)
    return [(jax.tree_util.keystr(k),v) for k,v in pairs],structure


def filekey(name):return hashlib.sha256(name.encode()).hexdigest()[:32]


def as_bytes(v):
    a=np.ascontiguousarray(np.asarray(jax.device_get(v)))
    return a.reshape(-1).view(np.uint8)


def initial(params,root,seed,mode):
    folder=root/'outputs/random'/f's{seed}'
    files=folder/'arrays';files.mkdir(parents=True,exist_ok=True)
    meta={};trunk=hashlib.sha256()
    for name,v in named(params.to_pure_dict())[0]:
        buf=as_bytes(v);sha=hashlib.sha256(buf).hexdigest()
        shared="'trunk'" in name
        filename=filekey(name)+'.bin';path=files/filename
        if not path.exists():
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as stream:buf.tofile(stream)
            tmp.replace(path)
        assert path.stat().st_size==len(buf)
        meta[name]=dict(name=filename,sha256=sha,shape=list(v.shape),dtype=str(v.dtype),size=int(v.size),bytes=len(buf))
        if shared:trunk.update(name.encode()+sha.encode())
    assert any("'trunk'" in name for name in meta)
    stamp=folder/(mode+'.json');write(stamp,dict(mode=mode,seed=seed,trunk_sha=trunk.hexdigest(),leaves=meta))
    reference=folder/'common_trunk.json'
    if reference.exists():assert json.loads(reference.read_text())['sha256']==trunk.hexdigest()
    else:write(reference,dict(sha256=trunk.hexdigest(),parameters=sum(v['size'] for n,v in meta.items() if "'trunk'" in n)))
    return meta,trunk.hexdigest()


def save(params,out,root,seed,step,meta,details):
    d=out/'parameters';d.mkdir(parents=True,exist_ok=True)
    files=root/'outputs/random'/f's{seed}/arrays'
    for name,v in named(params.to_pure_dict())[0]:
        row=meta[name].copy();raw=as_bytes(v);row['final_sha256']=hashlib.sha256(raw).hexdigest()
        if step and row['sha256']!=row['final_sha256']:
            base=np.memmap(files/row['name'],mode='r',dtype=np.uint8)
            p=d/(row['name']+'.z');tmp=p.with_suffix('.part');comp=zlib.compressobj(level=1)
            with tmp.open('wb') as dest:
                for i in range(0,len(raw),BLOCK):
                    dest.write(comp.compress(np.bitwise_xor(base[i:i+BLOCK],raw[i:i+BLOCK])))
                dest.write(comp.flush())
            tmp.replace(p);row['delta_bytes']=p.stat().st_size
        details.setdefault('leaves',{})[name]=row
    write(out/'receipt.json',dict(**details,step=step,seed=seed,format='random-xor-v1'))


def load_into(params,root,snapshot,receipt=None):
    d=json.loads((snapshot/'receipt.json').read_text()) if receipt is None else receipt
    base=root/'outputs/random'/f"s{d['seed']}/arrays"
    pairs,structure=named(params.to_pure_dict());values=[]
    for name,v in pairs:
        row=d['leaves'][name];original=np.memmap(base/row['name'],mode='r',dtype=np.uint8)
        assert hashlib.sha256(original).hexdigest()==row['sha256']
        raw=original
        if row.get('delta_bytes'):
            raw=np.empty_like(np.asarray(original));off=0;decomp=zlib.decompressobj()
            with (snapshot/'parameters'/(row['name']+'.z')).open('rb') as f:
                while payload:=f.read(1<<20):
                    while payload:
                        block=decomp.decompress(payload,BLOCK);payload=decomp.unconsumed_tail
                        if block:
                            item=np.frombuffer(block,np.uint8);raw[off:off+len(item)]=original[off:off+len(item)]^item;off+=len(item)
            assert off==len(raw) and decomp.eof
        assert hashlib.sha256(raw).hexdigest()==row['final_sha256']
        values.append(jax.device_put(np.asarray(raw).view(str(v.dtype)).reshape(v.shape)))
    params.replace_by_pure_dict(jax.tree_util.tree_unflatten(structure,values))
    return params


def save_optimizer(opt,folder,step,training):
    """Local continuation only; published inference snapshots retain exact independent weights."""
    import shutil
    final=folder/'resume';part=folder/'resume.writing';old=folder/'resume.older'
    if part.exists():shutil.rmtree(part)
    part.mkdir();manifest=[]
    for i,v in enumerate(jax.tree.leaves(opt)):
        raw=as_bytes(v);name=f'{i:03}.bin';path=part/name
        with path.open('wb') as f:raw.tofile(f)
        manifest.append(dict(name=name,size=len(raw),sha=hashlib.sha256(raw).hexdigest()))
    write(part/'ready.json',dict(step=step,leaves=manifest,training=training))
    if old.exists():shutil.rmtree(old)
    if final.exists():final.replace(old)
    part.replace(final)
    if old.exists():shutil.rmtree(old)


def restore_optimizer(template,folder):
    meta=json.loads((folder/'ready.json').read_text())
    leaves,tree=jax.tree_util.tree_flatten(template);assert len(leaves)==len(meta['leaves'])
    out=[]
    for item,v in zip(meta['leaves'],leaves):
        raw=np.memmap(folder/item['name'],mode='r',dtype=np.uint8)
        assert len(raw)==item['size'] and hashlib.sha256(raw).hexdigest()==item['sha']
        out.append(jax.device_put(raw.view(str(v.dtype)).reshape(v.shape)))
    return jax.tree_util.tree_unflatten(tree,out),meta
