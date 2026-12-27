"""Recapture the causal four-image history, verifying the archived off-axis origin."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from pixel_camera import PixelCamera


@torch.no_grad()
def run(root,server,projection):
    from sim_client import Sim
    spec=json.loads((root/'protocol.json').read_text());out=root/'history';out.mkdir(exist_ok=True)
    camera=PixelCamera('facebook/dinov2-base',projection).cuda().eval()
    sim=Sim(port=21812,server=str(server),log=str(root/'history_sim.log'))
    try:
        with np.load(root/'source_prefixes.npz') as src:
            for r in spec['cases']:
                key=r['key'];path=out/(key+'.npz')
                if path.exists():continue
                until=root/'scenes'/(key+'.npz')
                while not until.exists():time.sleep(10)
                with np.load(until) as f:
                    obs=sim.fresh_reset(r['suite'],r['task'],r['init']);assert sim.fingerprint()==str(f['start'])
                    actions=np.concatenate([src[key],np.repeat(f['actions'][0:1],4,axis=0)])
                    imgs=[]
                    for j,a in enumerate(actions):
                        obs=sim.step(a)
                        if len(actions)-1-j in (12,8,4,0):imgs.append(np.asarray(Image.fromarray(obs['img']).resize((224,224),Image.Resampling.BICUBIC)))
                    assert sim.fingerprint()==str(f['fork']) and np.array_equal(imgs[-1],f['rgb'])
                raw=camera.cells(camera.prefix(np.stack(imgs))).half().cpu().numpy()
                # Live encoder evaluation uses this exact four-image chronology. No portion
                # of a requested or candidate future occurs in these tensors.
                tmp=path.with_suffix('.part')
                with tmp.open('wb') as f:np.savez(f,cells=raw,actions=actions[-12:])
                tmp.replace(path)
    finally:sim.close()
    (root/'history.complete').write_text(str(len(spec['cases'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('server',type=Path);p.add_argument('projection',type=Path)
    a=p.parse_args();run(a.root,a.server,a.projection)
