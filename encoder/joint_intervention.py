"""Intervene on boundary placement after end-to-end visual and policy adaptation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from frame_eval import backbone,normalize
from frame_policy import ROOT,L,FramePolicy,language,write_json
from frame_timing import command,cut_indices


@torch.inference_mode()
def run(folder):
    images=np.load(ROOT/'frames224/all_img.npy',mmap_mode='r')
    index={e['ep']:e for e in json.loads((ROOT/'frames224/index.json').read_text())}
    text=language()
    for seed in (11,22,33):
        output=folder/f'joint_intervene_{seed}.json'
        if output.exists():continue
        name=f'inertia_credit_adapted_{seed}'
        ck=torch.load(folder/(name+'.pt'),weights_only=True)
        ids=json.loads((folder/(name+'.json')).read_text())
        norm=ck['norm'];model=FramePolicy(len(norm['xm'])).cuda().eval()
        model.load_state_dict(ck['model']);enc=backbone('inertia');enc.load_state_dict(ck['adapt'],strict=False)
        result={};prng=np.random.default_rng(seed+9800)
        for split in ['validation','unseen']:
            result[split]=[]
            for record in ids[split]:
                ep=record['ep'];r=index[ep];n=r['T']//L
                if not n:continue
                start=r['start'];features=[]
                for t in range(0,n*L,48):
                    x=normalize(torch.from_numpy(images[start+t:start+min(t+48,n*L)].copy()))
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        features.append(enc(x).float())
                x=(torch.cat(features)-norm['xm'])/norm['xs']
                h=model.encode(x.reshape(n,L,-1),text[r['task']][None].expand(n,-1))
                with np.load(ROOT/'frozen_feats'/f'episode_{ep:06d}.npz') as f:
                    a=torch.from_numpy(f['actions'][:n*L]).cuda().reshape(n,L,7)
                ci=cut_indices(model,h);row=dict(ep=ep,task=r['task'],frames=n*L,cuts=(ci+6).tolist())
                for key,ii in [('learned',ci),('midpoint',torch.full_like(ci,10)),('shuffled',ci[prng.permutation(n)])]:
                    row[key]=float((command(model,h,ii)-(a-norm['am'])/norm['ast']).abs().mean())
                result[split].append(row)
        # Independent online timings are sampled from familiar validation, separate from simulator trials.
        write_json(folder/f'joint_calibration_{seed}.json',[c for r in result['validation'] for c in r['cuts']])
        write_json(output,result);print('done',name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);run(p.parse_args().folder)
