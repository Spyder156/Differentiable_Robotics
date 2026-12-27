"""Finish scoring immutable actor weights without returning the camera to training mode."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from pixel_action import ActorVideoBank, PixelActor, measure
from train_actor import language
from train import atomic, sha


class InferenceOnly(PixelActor):
    def train(self,mode=True):
        # The original measurement helper restores training mode on exit. After a
        # global model freeze this transition is unnecessary and some Transformers
        # versions try to look up optional training kernels on the network.
        if mode:return self
        return super().train(False)


def run(root,data,store):
    out=root/'pixel_actor';freeze=json.loads((out/'freeze.json').read_text())
    for name,digest in freeze.items():assert sha(out/'models'/(name+'.pt'))==digest
    lang=language(out/'prior');bank=ActorVideoBank(root,data,store)
    cache=torch.from_numpy(np.load(out/'initial_features.npy')).cuda()
    prior=out/'prior';initial=root/'pixel/models/lastblock_straight_11.pt'
    check={}
    for name in freeze:
        m=InferenceOnly(root,name,initial,prior)
        ck=torch.load(out/'models'/(name+'.pt'),weights_only=True,map_location='cuda');m.load_export(ck)
        result=measure(m,bank,cache,lang,'unseen',ck['threshold'],False);path=out/(name+'_test.json')
        if path.exists():
            old=json.loads(path.read_text());drift=max(abs(old[key]-result[key]) for key in ('rank','chosen','fixed','retention'))
            phase_diff=sum(a['phase']!=b['phase'] for a,b in zip(old['rows'],result['rows']))
            assert drift<1e-7 and phase_diff==0,(name,drift,phase_diff)
            check[name]=dict(aggregate_drift=drift,phase_disagreements=phase_diff)
        else:atomic(path,result)
        print(name,result['chosen'],result['fixed'],flush=True)
        del m,ck;torch.cuda.empty_cache()
    atomic(out/'scoring_recovery.json',dict(source=sha(Path(__file__)),freeze=sha(out/'freeze.json'),parity_with_existing=check,
        reason='A remote optional training-kernel registry rate limit interrupted a post-evaluation transition back to training mode. All model weights had already frozen. Only that transition was suppressed for this offline scoring pass.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('store',type=Path);a=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.root,a.data,a.store)

