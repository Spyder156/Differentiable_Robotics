"""Same fitted oriented mixers, suppressing only the signed readout contribution."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from oriented import OrientedClock
from path_model import SEEDS,load_data,sha


@torch.inference_mode()
def prepare(folder,foundation):
    torch.set_num_threads(2)
    d=load_data(foundation/'inputs.npz');valid=(d['split']=='train')&d['eligible']
    x=torch.from_numpy(d['x'][valid]).float();c=torch.from_numpy(d['context'][valid]).float()
    scores=[];actual=[];ref=json.loads((folder/'oriented_fit.json').read_text())
    for seed,digest in zip(SEEDS,ref['files']):
        p=folder/'models'/f'full_geometry_{seed}_ordered1.pt';assert sha(p)==digest
        ck=torch.load(p,weights_only=True);net=OrientedClock(len(ck['cm']));net.load_state_dict(ck['weights']);net.eval()
        xs=((x-ck['mu'])/ck['sd']).clamp(-12,12);cs=((c-ck['cm'])/ck['cs']).clamp(-12,12)
        actual.append(net(xs,cs,'geometry')[0].numpy())
        net.direction_scale.zero_()
        scores.append(net(xs,cs,'geometry')[0].numpy())
    original=np.mean(actual,axis=0);off=np.mean(scores,axis=0);threshold=float(np.median(off))
    assert abs(float(np.median(original))-ref['threshold'])<.0001
    lock=dict(source_only=int(valid.sum()),fit=sha(folder/'oriented_fit.json'),protocol=sha(folder/'direction_protocol.json'),
        threshold=threshold,original_threshold=ref['threshold'],changed_on_source=int(((original>ref['threshold'])!=(off>threshold)).sum()))
    (folder/'direction_fit.json').write_text(json.dumps(lock,indent=2))


def install(reader,folder):
    lock=json.loads((folder/'direction_fit.json').read_text())
    assert lock['fit']==sha(folder/'oriented_fit.json') and lock['protocol']==sha(folder/'direction_protocol.json')
    name='oriented_unsigned_control'
    group=[]
    for fitted,ck in reader.models['oriented_geometry']:
        net=copy.deepcopy(fitted);net.direction_scale.data.zero_();group.append((net,ck))
    reader.models[name]=group;reader.definitions[name]=('adaptive','geometry');reader.lock['threshold'][name]=lock['threshold']


if __name__=='__main__':
    import sys
    prepare(*map(Path,sys.argv[1:]))
