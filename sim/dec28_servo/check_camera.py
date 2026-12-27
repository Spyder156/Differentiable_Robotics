"""Verify the deployed singleton image path against original source feature receipts."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from native import Vision


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('dino',type=Path);args=p.parse_args();torch.set_num_threads(1)
    runtime=Vision(args.root,args.dino);rows=[]
    with np.load(args.root/'camera_reference.npz') as f:
        for name,im,ref in zip(f['ids'],f['rgb'],f['raw']):
            z=runtime(im)['raw'];ref=ref.reshape(-1).astype('f');rows.append(dict(id=str(name),rms=float(np.sqrt(np.mean((z-ref)**2))),
                    cosine=float(z@ref/(np.linalg.norm(z)*np.linalg.norm(ref))),maximum_error=float(np.max(np.abs(z-ref)))))
    print(json.dumps(rows));assert all(r['cosine']>.995 for r in rows)
