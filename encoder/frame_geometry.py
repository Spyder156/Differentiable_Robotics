"""Per-encoder geometry on identical held-out frames after policy adaptation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from frame_eval import backbone, normalize
from frame_policy import ROOT,SEEDS,write_json


@torch.inference_mode()
def run(folder):
    out=folder.parent/'geometry.json'
    records=json.loads(out.read_text()) if out.exists() else {}
    reference=json.loads((folder/'inertia_frame_11.json').read_text())['unseen']
    index={r['ep']:r for r in json.loads((ROOT/'frames224/index.json').read_text())}
    images=np.load(ROOT/'frames224/all_img.npy',mmap_mode='r')
    starts=np.concatenate([index[r['ep']]['start']+np.linspace(1,r['frames']-2,8,dtype=int) for r in reference])
    cases=['raw_frame_11','smooth_frame_11','inertia_frame_11']+[f'{s}_adapted_{n}' for n in SEEDS for s in ['raw','inertia']]+[
        f'inertia_{m}_adapted_{n}' for n in SEEDS for m in ['fixed','credit','detach']]
    for case in cases:
        if case in records or not (folder/(case+'.json')).exists():continue
        ck=torch.load(folder/(case+'.pt'),weights_only=True)
        source=ck['source'];enc=backbone(source)
        if 'adapt' in ck:enc.load_state_dict(ck['adapt'],strict=False)
        include=[];turn=[]
        if source=='smooth':
            # Reproduce the episode-level EMA from archived fp16 features, including the prefix.
            for r in reference:
                with np.load(ROOT/'frozen_feats'/f"episode_{r['ep']:06d}.npz") as f:
                    x=torch.from_numpy(np.concatenate([f['cls'],f['grid'].reshape(r['frames'],-1)],1)).cuda().float()
                for t in range(1,len(x)):x[t]=.25*x[t]+.75*x[t-1]
                ids=torch.tensor(np.linspace(1,r['frames']-2,8,dtype=int),device='cuda')
                include.append(x[ids]);turn.append(torch.nn.functional.cosine_similarity(x[ids]-x[ids-1],x[ids+1]-x[ids]))
        else:
            for ids in np.array_split(starts,40):
                x=normalize(torch.from_numpy(images[(ids[:,None]+[-1,0,1]).flatten()]))
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    y=enc(x).float().reshape(len(ids),3,-1)
                include.append(y[:,1]);turn.append(torch.nn.functional.cosine_similarity(y[:,1]-y[:,0],y[:,2]-y[:,1]))
        feat=torch.cat(include).double();feat-=feat.mean(0)
        eig=torch.linalg.eigvalsh(feat@feat.T).clamp_min(0).flip(0)
        shares=eig/eig.sum()
        records[case]=dict(frames=len(starts),pc3=float(shares[:3].sum()),n90=int((shares.cumsum(0)<.9).sum())+1,
                           median_turn=float(torch.cat(turn).clamp(-1,1).acos().rad2deg().median()))
        write_json(out,records);print(case,records[case],flush=True)
        del enc
    print('coverage',len(records),len(cases),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);run(p.parse_args().folder)
