"""Paper figure using the first enrolled ordinary and missed grasp, with actual endpoints."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def build(root):
    colors=('#146a8a','#b64442')
    with np.load(root/'seed11_planes.npz') as f:
        ids=list(f['prefix_id']);ticks=f['native_ticks']
        paths=f['standalone_geometry_plane'];rows=[ids.index('n00_r0_'+name) for name in ('nominal','offset')]
        lims=np.stack([paths[rows].min(axis=(0,1,2)),paths[rows].max(axis=(0,1,2))])
        middle=lims.mean(axis=0);radius=.58*np.ptp(lims,axis=0).max()
        fig=plt.figure(figsize=(12.6,6.5),layout='constrained')
        grid=fig.add_gridspec(2,5,width_ratios=(1,1,1.35,1,1))
        titles=['Before closure','After lift attempt','Learned decision plane','Continue','Retry red mug']
        for row,idx in enumerate(rows):
            key=ids[idx]; meta=json.loads((root/'prefixes'/(key+'.json')).read_text())
            with np.load(root/'prefixes'/(key+'_terminal.npz')) as terminal:
                endpoints=terminal['rgb']
            for col in range(5):
                ax=fig.add_subplot(grid[row,col])
                if row==0:ax.set_title(titles[col],loc='left',fontsize=12,fontweight='bold',color='#224840')
                if col==2:
                    for g,(label,color) in enumerate(zip(('White goal','Red goal'),colors)):
                        pts=paths[idx,g];ax.plot(*pts.T,c=color,lw=1.5,label=label)
                        ax.scatter(*pts[0],s=25,facecolors='white',edgecolors=color)
                        ax.scatter(*pts[-1],s=25,c=color)
                    ax.set_xlim(middle[0]-radius,middle[0]+radius)
                    ax.set_ylim(middle[1]-radius,middle[1]+radius)
                    ax.set_aspect('equal');ax.tick_params(labelsize=7,length=2)
                    if row==0:ax.legend(fontsize=7,frameon=False,loc='upper right',handlelength=1.5)
                    ax.set_xlabel('Same learned axes in both rows',fontsize=8)
                else:
                    image={0:f['rgb'][idx,0],1:f['rgb'][idx,-1],3:endpoints[0],4:endpoints[2]}[col]
                    ax.imshow(image);ax.set_xticks([]);ax.set_yticks([])
                    if col in (0,1):label=f'Native control {ticks[0 if col==0 else -1]}'
                    else:
                        flags=meta['success'][0 if col==3 else 2]
                        delivered=' and '.join(n for n,on in zip(('white','red'),flags) if on)
                        label=(delivered.capitalize()+' mug on plate') if delivered else 'Neither mug on plate'
                    ax.set_xlabel(label,fontsize=9)
                    if col==0:ax.set_ylabel(('Ordinary grasp','Offset grasp')[row],fontsize=12,fontweight='bold')
                for s in ax.spines.values():s.set_color('#b9c9bf')
        fig.suptitle('One physical grasp, two goal-conditioned trajectories',fontsize=19,fontweight='bold',x=.02,ha='left')
        for fmt in ('png','pdf'):
            fig.savefig(root/('grasp-geometry.'+fmt),dpi=175,bbox_inches='tight')
        plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    build(p.parse_args().root)
