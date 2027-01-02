"""Export a parameter's exact random-initializer graph without a checkpoint or training data."""
import argparse
import json
from pathlib import Path

import flax.nnx as nnx
import jax
from jax import export
import jax.numpy as jnp
from checkpoint import named
from full_model import make


def execute(root,full=False):
    parent=root/'outputs/random/s11'
    ref=json.loads((parent/'turn.json').read_text())['leaves']
    out=root/'outputs/initial_ir';out.mkdir(exist_ok=True)
    choices=sorted(ref,key=lambda k:(ref[k]['size'],k))
    if not full:
        choices=[k for k in choices if 1_000<=ref[k]['size']<=2_200_000
                 and ('kernel' in k or 'pos_embedding' in k or 'position' in k or 'embedding' in k)]
        choices=choices[:8]
    manifest={}
    for name in choices:
        row=ref[name];dest=out/(row['name']+'.jax')
        if not dest.exists():
            def leaf(seed):
                actual=nnx.state(make(seed,'turn'),nnx.Param).to_pure_dict()
                return dict(named(actual)[0])[name]
            handle=export.export(jax.jit(leaf),platforms=('cpu',))(jax.ShapeDtypeStruct((),jnp.uint32))
            part=dest.with_suffix('.part');part.write_bytes(handle.serialize());part.replace(dest)
        manifest[name]=row
    (out/('all.json' if full else 'sample.json')).write_text(json.dumps(manifest,indent=2))
    print('Exported',len(manifest),'portable initializer graphs',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.add_argument('--root',type=Path,default=Path('/workspace/full_pi_pilot'))
    a=p.parse_args();execute(a.root,a.all)
