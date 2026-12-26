"""Cache the preregistered visual representation without mixing in task or proprioception."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from straight_runtime import VisualStream
from train_actor import ROOT,digest,atomic

@torch.inference_mode()
def run(root,variant):
    weight=root/'encoders'/(variant+'.pt');folder=root/'data'/variant;folder.mkdir(parents=True,exist_ok=True)
    stream=VisualStream(weight,root/'data/projections.npz','cuda');ledger={'weight':digest(weight),'projection':digest(root/'data/projections.npz'),'variant':variant,'source':'raw'}
    lock=folder/'source.json'
    if lock.exists() and json.loads(lock.read_text())!=ledger:raise ValueError('Different visual source introduced')
    atomic(lock,ledger);rows=[r for v in json.loads((root/'data/design.json').read_text())['splits'].values() for r in v];count=0
    for row in rows:
        dest=folder/row['file']
        if not dest.exists():
            with np.load(root/'data/episodes'/row['file']) as f:raw=f['raw']
            outputs=[stream.from_cells(x).half().cpu().numpy() for x in np.array_split(raw,max(1,(len(raw)+255)//256))]
            temp=dest.with_suffix('.part')
            with temp.open('wb') as target:np.savez(target,v=np.concatenate(outputs))
            temp.replace(dest)
        count+=1
        if count%200==0:print(variant,count,flush=True)
    atomic(folder/'complete.json',dict(episodes=count,**ledger))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['predictive','straight']);a=p.parse_args();run(ROOT,a.variant)
