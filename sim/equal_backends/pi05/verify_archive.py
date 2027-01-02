"""Verify exact original random and recovered post-training bytes without any GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import zlib
import numpy as np

BLOCK=8<<20


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def tree(root,receipt,initial_digests=None):
    entry=json.loads(receipt.read_text());base=root/'random'/f"s{entry['seed']}/arrays"
    checked=0;nbytes=0;delta_bytes=0
    for name,s in entry['leaves'].items():
        source=base/s['name'];assert source.stat().st_size==s['bytes']
        if initial_digests is None or source not in initial_digests:
            assert digest(source)==s['sha256'],source
            if initial_digests is not None:initial_digests.add(source)
        if not s.get('delta_bytes'):
            assert s['final_sha256']==s['sha256']
        else:
            path=receipt.parent/'parameters'/(s['name']+'.z')
            assert path.stat().st_size==s['delta_bytes'],path
            h=hashlib.sha256();offset=0;z=zlib.decompressobj()
            with source.open('rb') as f,path.open('rb') as packets:
                while payload:=packets.read(1<<20):
                    while payload:
                        diff=z.decompress(payload,BLOCK);payload=z.unconsumed_tail
                        orig=f.read(len(diff));assert len(orig)==len(diff)
                        h.update(np.frombuffer(orig,np.uint8)^np.frombuffer(diff,np.uint8));offset+=len(diff)
                assert z.eof and offset==s['bytes'] and h.hexdigest()==s['final_sha256'],name
            delta_bytes+=s['delta_bytes']
        checked+=1;nbytes+=s['bytes']
    return dict(mode=entry['mode'],step=entry['step'],receipt_sha256=digest(receipt),leaves=checked,
                reconstructed_parameter_bytes=nbytes,stored_delta_bytes=delta_bytes,trunk_sha=entry['trunk_init_sha'],
                source_tensor_digest=entry['source_tensor_digest'],flow_draw_digest=entry['real_flow_noise_time_digest'])


def verify(root,steps,modes):
    data=[];seen=set()
    for step in steps:
        rows=[]
        for mode in modes:
            record=tree(root/'outputs',root/'outputs'/mode/f'step{step:06d}/receipt.json',seen);rows.append(record)
        for key in ('trunk_sha','source_tensor_digest','flow_draw_digest'):assert len({r[key] for r in rows})==1,key
        data.extend(rows)
    result=dict(verified=True,snapshots=data,source_norm_sha256=digest(root/'outputs/norm.json'))
    dest=root/('verified_'+str(max(steps))+'.json');tmp=dest.with_suffix('.part')
    tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(dest)
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--steps',type=int,nargs='+',required=True)
    p.add_argument('--modes',nargs='+',default=['stock','turn']);a=p.parse_args();print(verify(a.root,a.steps,a.modes))
