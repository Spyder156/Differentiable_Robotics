"""Export exact per-demonstration spatial tokens for downstream motor training."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from straight_runtime import VisualStream
from train import sha,atomic


def run(root,data,name,ck):
    out=root/'caches'/name;out.mkdir(parents=True,exist_ok=True)
    stream=VisualStream(ck,data/'projections.npz')
    design=json.loads((data/'design.json').read_text())['splits'];rows=[]
    for split,episodes in design.items():
        for r in episodes:
            dest=out/r['file']
            if not dest.exists():
                with np.load(data/'episodes'/r['file']) as f:raw=f['raw']
                with torch.inference_mode():z=torch.cat([stream.from_cells(part) for part in np.array_split(raw,(len(raw)+95)//96)]).half().cpu().numpy()
                tmp=dest.with_suffix('.part')
                with tmp.open('wb') as file:np.savez(file,z=z)
                tmp.replace(dest)
            rows.append(dict(file=r['file'],task=r['task'],id=r['id'],split=split,sha=sha(dest)))
    atomic(out/'manifest.json',dict(checkpoint=sha(ck),projection=sha(data/'projections.npz'),format='z[T,17,32] fp16 for robot-control step t, frame-local',rows=rows));print(name,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('name');p.add_argument('ck',type=Path);a=p.parse_args();run(a.root,a.base,a.name,a.ck)

