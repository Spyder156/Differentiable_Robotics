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
def render(out):
    # EP 0 uses the first range in the prepared memmap; verify against the index.
    import json
    episode=next(e for e in json.loads((ROOT/'frames224/index.json').read_text()) if e['ep']==0)
    images=np.load(ROOT/'frames224/all_img.npy',mmap_mode='r')[episode['start']:episode['start']+episode['T']]
    which=[len(images)//4,len(images)//2,len(images)-1]
    fig,axes=plt.subplots(3,3,figsize=(9,8.5),layout='constrained')
    for i,t in enumerate(which):
        axes[i,0].imshow(images[t]);axes[i,0].set_ylabel(f'Frame {t}')
    for col,src in enumerate(['smooth','inertia'],1):
        enc=backbone(src);out_maps=[];history=None
        for start in range(0,len(images),16):
            x=normalize(torch.from_numpy(images[start:start+16].copy()))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                patches=enc.backbone(pixel_values=x).last_hidden_state[:,1:]
                if src=='inertia':
                    patches=enc.grid(patches)
            for patches_t in patches.float():
                history=patches_t if src=='inertia' or history is None else .25*patches_t+.75*history
                out_maps.append(history)
        all_maps=torch.stack(out_maps)
        sample=all_maps[::4].reshape(-1,all_maps.shape[-1])
        mean=sample.mean(0);sample=sample-mean
        _,v=torch.linalg.eigh(sample.T@sample)
        rgb=(all_maps-mean)@v[:,-3:].flip(1)
        bounds=torch.quantile(rgb.flatten(0,1),rgb.new_tensor([.01,.99]),dim=0)
        rgb=((rgb-bounds[0])/(bounds[1]-bounds[0]).clamp_min(1e-8)).clamp(0,1)
        for i,t in enumerate(which):
            axes[i,col].imshow(rgb[t].reshape(16,16,3).cpu(),interpolation='nearest')
    for ax,name in zip(axes[0],['Camera','Smoothed DINO','INERTIA v1c · step 6000']):ax.set_title(name)
    for ax in axes.flat:ax.set(xticks=[],yticks=[])
    fig.suptitle('Visual features before spatial pooling',fontsize=17)
    fig.supxlabel('16 × 16 patches per frame. INERTIA uses its learned linear grid projection.\nEach encoder has its own PCA color basis, held fixed across the episode.',fontsize=10)
    fig.savefig(out,dpi=165)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);render(p.parse_args().out)
