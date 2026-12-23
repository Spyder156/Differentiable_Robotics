"""Render the pre-pooling patch activations on the prepared RunPod."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from frame_eval import backbone,normalize
from frame_policy import ROOT


@torch.inference_mode()
def render(out, adapted=None):
    # EP 0 uses the first range in the prepared memmap; verify against the index.
    import json
    episode=next(e for e in json.loads((ROOT/'frames224/index.json').read_text()) if e['ep']==0)
    images=np.load(ROOT/'frames224/all_img.npy',mmap_mode='r')[episode['start']:episode['start']+episode['T']]
    which=[len(images)//4,len(images)//2,len(images)-1]
    sources=['smooth','inertia']+(['adapted'] if adapted else [])
    fig,axes=plt.subplots(3,len(sources)+1,figsize=(3*(len(sources)+1),8.5),layout='constrained')
    for i,t in enumerate(which):
        axes[i,0].imshow(images[t]);axes[i,0].set_ylabel(f'Frame {t}')
    for col,src in enumerate(sources,1):
        enc=backbone('inertia' if src=='adapted' else src);out_maps=[];history=None
        if src=='adapted':
            ck=torch.load(adapted,weights_only=True)
            assert ck['source']=='inertia' and ck['mode']=='frame'
            enc.load_state_dict(ck['adapt'],strict=False)
        for start in range(0,len(images),16):
            x=normalize(torch.from_numpy(images[start:start+16].copy()))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                patches=enc.backbone(pixel_values=x).last_hidden_state[:,1:]
                if src!='smooth':
                    patches=enc.grid(patches)
            for patches_t in patches.float():
                history=patches_t if src!='smooth' or history is None else .25*patches_t+.75*history
                out_maps.append(history)
        all_maps=torch.stack(out_maps)
        if src!='adapted':
            sample=all_maps[::4].reshape(-1,all_maps.shape[-1])
            mean=sample.mean(0);sample=sample-mean
            _,v=torch.linalg.eigh(sample.T@sample)
            basis=v[:,-3:].flip(1)
        rgb=(all_maps-mean)@basis
        if src!='adapted':
            bounds=torch.quantile(rgb.flatten(0,1),rgb.new_tensor([.01,.99]),dim=0)
        rgb=((rgb-bounds[0])/(bounds[1]-bounds[0]).clamp_min(1e-8)).clamp(0,1)
        for i,t in enumerate(which):
            axes[i,col].imshow(rgb[t].reshape(16,16,3).cpu(),interpolation='nearest')
    for ax,name in zip(axes[0],['Camera','Smoothed DINO','INERTIA v1c · step 6000','INERTIA · action-adapted']):ax.set_title(name)
    for ax in axes.flat:ax.set(xticks=[],yticks=[])
    fig.suptitle('Visual features before spatial pooling',fontsize=17)
    legend=f"Both INERTIA columns share the v1c basis and color limits. Action adaptation uses seed {ck['seed']}." if adapted else 'Each encoder has its own PCA color basis, held fixed across the episode.'
    fig.supxlabel('16 × 16 patches per frame. INERTIA uses its learned linear grid projection.\n'+legend,fontsize=10)
    fig.savefig(out,dpi=165)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--adapted',type=Path)
    args=p.parse_args();render(args.out,args.adapted)
