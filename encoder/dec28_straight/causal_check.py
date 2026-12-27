"""Test the deployed camera/mixer boundary for prefix invariance on a real episode."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from straight_runtime import VisualStream
from train import atomic,sha


@torch.inference_mode()
def run(root,base):
    rows=json.loads((base/'design.json').read_text())['splits']['train'];row=sorted(rows,key=lambda r:r['id'])[0];x=np.load(base/'episodes'/row['file'])['raw'][:32]
    paths=list((root/'guarded/models').glob('*.pt'))+list((root/'transport/models').glob('*.pt'))+list((root/'models').glob('*.pt'));records={}
    for path in paths:
        stream=VisualStream(path,base/'projections.npz');full=stream.from_cells(x)
        batch=torch.cat([stream.from_cells(v[None]) for v in x]);prefix=stream.from_cells(x[:12])
        future=x.copy();future[12:]=np.flip(future[12:],axis=0);changed=stream.from_cells(future)
        err=[float((batch-full).abs().max()),float((prefix-full[:12]).abs().max()),float((changed[:12]-full[:12]).abs().max())]
        if not all(e<.002 for e in err):raise ValueError((path,err))
        records[str(path.relative_to(root))]=dict(hash=sha(path),single_max_abs=err[0],prefix_max_abs=err[1],permuted_future_max_abs=err[2])
    atomic(root/'causality.json',dict(source=row['id'],frames=len(x),cut=12,epsilon=.002,checks=records))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);a=p.parse_args();run(a.root,a.base)

