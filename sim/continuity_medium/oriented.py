"""Score the signed change of tangent against a goal/plan-conditioned direction."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from path_model import VISUAL, SEEDS, fit, load_data, sha
from reader import VisualClock


class OrientedClock(VisualClock):
    def __init__(self,context_size):
        super().__init__(context_size,style='adaptive')
        self.direction=nn.Linear(96,VISUAL,bias=False)
        self.direction_scale=nn.Parameter(torch.tensor(0.0))

    def geometric_benefit(self,a,b,stable,context,turn):
        # The goal/plan can select a direction. Every contribution from it
        # vanishes when the two normalized visual tangents coincide.
        direction=F.normalize(self.direction(context),dim=-1,eps=1e-6)
        projection=((b-a)*direction).sum(-1)*(VISUAL**.5/2)
        projection=torch.where(stable,projection,0.)
        return super().geometric_benefit(a,b,stable,context,turn)+self.direction_scale*projection


def train(root,foundation):
    torch.set_num_threads(3)
    d=load_data(foundation/'inputs.npz');assert set(d['split'])=={'train','val'}
    d['success']=np.load(foundation/'utility_labels.npy')
    models=root/'models';models.mkdir(exist_ok=True)
    lock=dict(protocol=sha(root/'oriented_protocol.json'),inputs=sha(foundation/'inputs.npz'),
        labels=sha(foundation/'utility_labels.npy'),source_code=sha(__file__),files=[],selected=[],direction_scale=[])
    scores=[]
    for seed in SEEDS:
        fit(d,models,'full','geometry',seed,True,factory=OrientedClock,minimum_step=25)
        p=models/f'full_geometry_{seed}_ordered1.pt'
        ckpt=torch.load(p,weights_only=True)
        lock['files'].append(sha(p));lock['selected'].append(ckpt['selected'])
        lock['direction_scale'].append(ckpt['weights']['direction_scale'].item())
        with np.load(p.with_suffix('.npz')) as f:scores.append(f['score'][f['src']])
    lock['threshold']=float(np.median(np.mean(scores,axis=0)))
    (root/'oriented_fit.json').write_text(json.dumps(lock,indent=2))


def install(reader,root,foundation):
    lock=json.loads((root/'oriented_fit.json').read_text())
    assert lock['protocol']==sha(root/'oriented_protocol.json') and lock['inputs']==sha(foundation/'inputs.npz')
    assert lock['labels']==sha(foundation/'utility_labels.npy') and lock['source_code']==sha(__file__)
    name='oriented_geometry';reader.definitions[name]=('adaptive','geometry')
    reader.lock['threshold'][name]=lock['threshold'];group=[]
    for seed,digest in zip(SEEDS,lock['files']):
        p=root/'models'/f'full_geometry_{seed}_ordered1.pt'
        assert sha(p)==digest
        ckpt=torch.load(p,weights_only=True);net=OrientedClock(len(ckpt['cm']));net.load_state_dict(ckpt['weights'])
        group.append((net.eval(),ckpt))
    reader.models[name]=group


if __name__=='__main__':
    import sys
    train(*map(Path,sys.argv[1:]))
