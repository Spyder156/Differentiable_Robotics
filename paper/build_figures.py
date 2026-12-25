"""Render manuscript assets from predetermined held-out histories and simulator forks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from PIL import Image
from architecture import architecture


def build(archive,out):
    display=archive/'multichunk/display'
    doc=json.loads((display/'trajectories.json').read_text());episode=doc['episodes'][0]
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42})
    architecture(out)
    fig=plt.figure(figsize=(7.35,4.1),layout='constrained')
    grid=fig.add_gridspec(3,1,height_ratios=[1.0,1.22,.58])
    imgs=grid[0].subgridspec(1,5)
    for j,i in enumerate(np.linspace(0,len(episode['frames'])-1,5,dtype=int)):
        item=episode['frames'][i];ax=fig.add_subplot(imgs[0,j])
        ax.imshow(Image.open(display/item['image']));ax.axis('off');ax.set_title('frame '+str(item['frame']),fontsize=8,pad=2)
    sub=grid[1].subgridspec(1,4)
    group=['raw_dino','smoothed_dino','inertia','fusion_geometry']
    limits=np.concatenate([np.asarray(episode['xyz'][s])[:,:2] for s in group[:2]])
    for j,(name,label) in enumerate(zip(group,['DINO','DINO, temporal EMA','INERTIA','Enriched trajectory'])):
        ax=fig.add_subplot(sub[0,j]);xy=np.asarray(episode['xyz'][name])[:,:2]
        seg=np.stack([xy[:-1],xy[1:]],axis=1)
        lc=LineCollection(seg,cmap='viridis',linewidths=1.2);lc.set_array(np.arange(len(seg)))
        ax.add_collection(lc);ax.update_datalim(limits if j<2 else xy);ax.autoscale();ax.set_aspect('equal',adjustable='datalim')
        ax.set_xticks([]);ax.set_yticks([]);ax.set_title(label,fontsize=8)
        for spine in ax.spines.values():spine.set_color('#ccd3d0')
    ax=fig.add_subplot(grid[2])
    for j,(name,label) in enumerate([('geometry','Learned turns'),('free','Direct gate')]):
        marks=episode['boundaries'][name]
        ax.vlines(marks,j-.28,j+.28,color=('#245e58','#975531')[j],linewidth=.9)
    ax.set_yticks([0,1],['Learned turns','Direct gate']);ax.set_xlim(0,len(episode['gripper_command']))
    ax.set_xlabel('Demonstration frame');ax.spines[['right','top','left']].set_visible(False)
    fig.savefig(out/'trajectory.pdf');plt.close(fig)

    root=archive/'grasp_branch/identity'
    prefix='i038_s00'
    with np.load(root/'visual'/(prefix+'.npz')) as z:frames=z['rgb']
    outcomes=json.loads((root/'visual'/(prefix+'.json')).read_text())['success']
    fig,axs=plt.subplots(1,4,figsize=(7.35,1.9),layout='constrained')
    labels=['Observed grasp','Continue','Reacquire white','Reacquire red']
    for i,(image,ax,title) in enumerate(zip(frames,axs,labels)):
        ax.imshow(image);ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
        if i:
            successes=[c for c,ok in zip(('white','red'),outcomes[i-1]) if ok]
            ax.set_xlabel('Placed: '+(', '.join(successes) or 'neither'),fontsize=8)
    fig.savefig(out/'fork.pdf');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();build(a.archive,a.out)
