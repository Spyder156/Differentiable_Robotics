"""Use the source camera on new off-axis native motor trials."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from pixel_camera import PixelCamera


@torch.inference_mode()
def run(root, projection):
    model=PixelCamera('facebook/dinov2-base',projection).cuda().eval()
    def embed(x):
        return model.cells(model.prefix(x)).half().cpu().numpy()
    with np.load(root/'source_camera_receipt.npz') as r:
        source=np.concatenate([r['history'],r['future'].reshape(-1,224,224,3)],0)
        raw=embed(source).astype(np.float32).reshape(18,-1)
        old=r['features'].astype(np.float32).reshape(raw.shape)
        cosine=(raw*old).sum(1)/(np.linalg.norm(raw,axis=1)*np.linalg.norm(old,axis=1))
        audit=dict(min_cosine=float(cosine.min()),max_absolute=float(abs(raw-old).max()))
        (root/'camera_parity.json').write_text(json.dumps(audit,indent=2))
        assert cosine.min()>.995, audit
    out=root/'features';out.mkdir(exist_ok=True)
    cases=json.loads((root/'protocol.json').read_text())['cases']
    while True:
        ended=0
        for row in cases:
            k=row['key'];dst=out/(k+'.npz')
            if dst.is_file():ended+=1;continue
            path=root/'scenes'/(k+'.npz')
            if not path.is_file():continue
            with np.load(path) as p:
                images=np.concatenate([p['rgb'][None],p['images'].reshape(-1,224,224,3)])
                z=embed(images)
                tmp=dst.with_suffix('.part')
                with tmp.open('wb') as f:np.savez_compressed(f,start=z[0],targets=z[1:].reshape(21,2,17,32),q=p['q'],future_q=p['state'],actions=p['actions'])
                tmp.replace(dst)
            ended+=1
        if ended==len(cases):break
        time.sleep(8)
    (root/'features.complete').write_text(str(ended))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('projection',type=Path)
    a=p.parse_args();run(a.root,a.projection)
