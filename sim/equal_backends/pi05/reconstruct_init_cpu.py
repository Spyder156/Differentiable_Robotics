"""Bounded CPU archive reconstruction; each leaf is accepted only at its recorded GPU SHA."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import jax
from jax import export
import jax.numpy as jnp
import numpy as np


def run(ir,output,manifest,limit_mib):
    specs=json.loads((ir/manifest).read_text());output.mkdir(parents=True,exist_ok=True);seen={}
    for name,row in specs.items():
        if row['bytes']>limit_mib*1024**2:continue
        target=output/row['name']
        if target.exists():
            with target.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()==row['sha256']:
                    seen[name]=dict(bytes=row['bytes'],matches=True,previous=True);continue
        representation=export.deserialize(bytearray((ir/(row['name']+'.jax')).read_bytes()))
        a=jax.jit(representation.call)(jnp.uint32(11))
        cpu=np.ascontiguousarray(jax.device_get(a)).reshape(-1).view(np.uint8)
        got=hashlib.sha256(cpu).hexdigest();ok=got==row['sha256']
        if ok:
            tmp=target.with_suffix('.cpu.part')
            with tmp.open('wb') as f:cpu.tofile(f)
            tmp.replace(target)
        seen[name]=dict(bytes=row['bytes'],cpu_sha=got,gpu_sha=row['sha256'],matches=ok)
        del cpu,a,representation;jax.clear_caches();gc.collect()
    (ir/('reconstruction_'+manifest)).write_text(json.dumps(seen,indent=2)+'\n')
    print('Verified',sum(r['matches'] for r in seen.values()),'of',len(seen),'leaves')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('ir',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--manifest',default='sample.json');p.add_argument('--limit-mib',type=int,default=8)
    a=p.parse_args();run(a.ir,a.output,a.manifest,a.limit_mib)
