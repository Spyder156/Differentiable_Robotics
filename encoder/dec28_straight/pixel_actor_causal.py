"""Audit future masking and singleton camera execution on source observations."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from pixel_action import PixelActor, VARIANTS
from train import atomic, sha
from train_actor import language


@torch.inference_mode()
def run(root,data,store):
    folder=root/'pixel_actor'
    while not (folder/'freeze.json').is_file():time.sleep(20)
    freeze=json.loads((folder/'freeze.json').read_text())
    rows=json.loads((root/'pixel/windows.json').read_text())['windows']
    index=next(i for i,r in enumerate(rows) if r['split']=='train')
    row=rows[index];t=row['t'];pidx=np.arange(t,t+25)-1
    with np.load(data/'episodes'/row['file']) as f:
        q=torch.from_numpy(f['q'][t:t+25]).cuda()[None]
        prior=f['a'][pidx.clip(0)]
        if t==0:prior[0]=0
        prev=torch.from_numpy(prior).cuda()[None]
    language_vector=language(folder/'prior')[[row['task']]]
    h=torch.from_numpy(np.load(store/f'w{index:05d}.npy')[:25]).cuda()[None]
    records={}
    for variant in ('initial',)+VARIANTS:
        f=folder/'models'/(variant+'.pt');assert sha(f)==freeze[variant]
        m=PixelActor(root,variant,root/'pixel/models/lastblock_straight_11.pt',folder/'prior')
        m.load_export(torch.load(f,weights_only=True,map_location='cuda'));m.eval()
        def observe(img,state,command):
            z=m.image(img);a=m.actor
            with torch.autocast('cuda',dtype=torch.bfloat16):
                mixed=a.observe(z,state,command,language_vector)
                arm=a.plan(mixed[:,8:14])[0]
            return z,mixed,arm,m.clock(mixed[:,5:].float())
        # Command 0 is at local frame 5. Frame 13 is phase 8, itself observable.
        original=observe(h,q,prev);cut=14
        newh=h.clone();newq=q.clone();newp=prev.clone()
        newh[:,cut:]=h[:,cut:].flip(1)+.25
        newq[:,cut:]=q[:,cut:].flip(1)+.1
        newp[:,cut:]=-prev[:,cut:]
        changed=observe(newh,newq,newp)
        online=torch.cat([m.image(h[:,j:j+1]) for j in range(14)],1)
        def difference(a,b):return float((a.float()-b.float()).abs().max())
        result=dict(prefix_pixels=difference(original[0][:,:cut],changed[0][:,:cut]),
                    prefix_mixed=difference(original[1][:,:cut],changed[1][:,:cut]),
                    prefix_scores=difference(original[3][:,:cut-5],changed[3][:,:cut-5]),
                    plan_at_phase8=difference(original[2],changed[2]),
                    singleton_camera=difference(original[0][:,:cut],online),
                    observed_future_score_change=difference(original[3][:,cut-5:],changed[3][:,cut-5:]))
        assert max(result[k] for k in ('prefix_pixels','prefix_mixed','prefix_scores','plan_at_phase8'))==0,result
        assert result['observed_future_score_change']>0,result
        records[variant]=result
    atomic(folder/'causal_audit.json',dict(freeze=sha(folder/'freeze.json'),source_window=row,
           current_phase=8,perturbed_from_phase=9,results=records))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('store',type=Path)
    a=p.parse_args();torch.set_num_threads(2);run(a.root,a.data,a.store)

