"""Use the sealed block-balanced action readout on untouched episode histories."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from prepare import protocol
from readouts import MotorProbe,predict,words
from state_readout import StateSource,load_projected,reduced
from state_train import Projector,file_hash


def run(previous,root):
    folder=root/'balanced';lock=json.loads((folder/'freeze.json').read_text());proj=Projector(root/'projection.pt');split,_=protocol(previous);test=load_projected(split['unseen'],proj);language=words();groups={};torch.set_float32_matmul_precision('high')
    for seed in [11,22,33]:
        ck=folder/f's{seed}.pt';assert file_hash(ck)==lock['weights'][str(seed)];state=torch.load(ck,map_location='cuda',weights_only=True);net=MotorProbe().cuda().eval();net.load_state_dict(state['model']);rows=predict(net,reduced(test,StateSource(root,f'joint_s{seed}',proj),state['pca']),language,state['am'],state['sd']);(folder/f'test_s{seed}.json').write_text(json.dumps(rows));groups.setdefault('balanced_joint',[]).append(rows)
        for name in ['posterior','innovation','joint','ema_bandwidth']:
            groups.setdefault(name,[]).append(json.loads((root/'results'/f'{name}_s{seed}.json').read_text())['episodes'])
    ref=groups['balanced_joint'][0];tasks=np.array([r['task'] for r in ref]);frames=np.array([r['frames'] for r in ref]);table={};values={}
    for name,seeds in groups.items():
        m=np.mean([[r['mae'] for r in s] for s in seeds],axis=0);values[name]=np.array([np.average(m[tasks==t],weights=frames[tasks==t]) for t in np.unique(tasks)]);table[name]=float(np.average(m,weights=frames))
    intervals={}
    for n in values:
        d=values['balanced_joint']-values[n];rng=np.random.default_rng(631);vals=d[rng.integers(len(d),size=(10000,len(d)))].mean(1);intervals[n]=[float(d.mean()),*np.percentile(vals,[2.5,97.5]).tolist()]
    (folder/'summary.json').write_text(json.dumps(dict(metrics=table,balanced_joint_minus=intervals),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.previous,a.root)
