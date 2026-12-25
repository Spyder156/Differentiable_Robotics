"""Validate the deployable full RGB encoder against the cached-tail training path."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from anchor import BASE,components,next_move
from grasp_state import Features
from multichunk import Mixer
from pixel_train import Tail,features,normalized,VISION


def verify(base):
    rows=json.loads((base/'cache/manifest.json').read_text())['splits']['validation'];row=rows[0];i=row['id'];root=BASE.parent.parent
    index={r['ep']:r['start'] for r in json.loads((root/'frames224/index.json').read_text())};frames=np.load(root/'frames224/all_img.npy',mmap_mode='r');start=index[i]
    with np.load(base/'cache/episodes'/row['file']) as z:
        surface=torch.tensor(z['z'][:11],device='cuda',dtype=torch.float32);q=torch.tensor(z['q'][:11],device='cuda',dtype=torch.float32);a=torch.tensor(z['a'][:11],device='cuda')
    prev=F.pad(a[:-1],(0,0,1,0));folder=base/'pixel_models';pol,dec=components('cuda');report={}
    for tag in ('frozen','adapted'):
        ck=torch.load(folder/f'geometry_{tag}_s11.pt',map_location='cuda',weights_only=True);vision=Features(VISION).cuda().eval();original=dict(vision.named_parameters())
        if any(k not in original or original[k].shape!=v.shape for k,v in ck['vision'].items()):raise ValueError('Unexpected vision tensor')
        vision.load_state_dict(ck['vision'],strict=False);vision.requires_grad_(False);model=Mixer(2304).cuda().eval();model.load_state_dict(ck['model']);model.requires_grad_(False)
        tail=Tail(vision).cuda().eval();tail.requires_grad_(False);cache=features(tail,base/'pixel_hidden'/f'{i}.npy',0,11,False)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            genuine=vision(normalized(frames[start:start+11])).float()
        relative=float((cache-genuine).norm()/genuine.norm());score=[]
        for v in (genuine,cache):
            hs,_=model.sequence(surface[None],q[None],prev[None],inertia=v[None]);score.append(float(model.scores(hs,'geometry')[0,-1]))
        rgb=normalized(frames[start+10:start+11]).requires_grad_(True)
        with torch.autocast('cuda',dtype=torch.bfloat16):latest=vision(rgb).float()
        combined=torch.cat((genuine[:-1].detach(),latest))
        # cuDNN's inference GRU omits the workspace needed for an input gradient.
        with torch.backends.cudnn.flags(enabled=False):
            states,_=model.sequence(surface[None],q[None],prev[None],inertia=combined[None])
        s=model.scores(states,'geometry')[0,-1]
        g1=torch.autograd.grad(s,rgb,retain_graph=True)[0];b=next_move(pol,surface[0],[]);m=model.destination_move(b,states[0,-1]);act=dec(surface[-1][None,None],(surface[-1]+m)[None],surface[-1][None],torch.zeros((1,1),device='cuda',dtype=torch.bool))[0,0]
        g2=torch.autograd.grad(act.square().mean(),rgb)[0];record=dict(episode=i,relative_feature_error=relative,raw_cached_gate_scores=score,vision_parameter_tensors=len(ck['vision']),raw_pixel_gate_gradient_norm=float(g1.norm()),raw_pixel_fresh_action_sensitivity=float(g2.norm()))
        if relative>.035 or abs(score[0]-score[1])>.025 or min(record['raw_pixel_gate_gradient_norm'],record['raw_pixel_fresh_action_sensitivity'])<=0:raise ValueError(record)
        report[tag]=record;print(tag,record,flush=True)
    (folder/'vision_load_parity.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);verify(p.parse_args().root)
