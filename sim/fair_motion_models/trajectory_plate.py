"""Export measured DINO and EMA trajectories on identical source-fitted axes."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from mirror import BASE


def main():
    root=BASE/'reader'; js=(root/'episode_data.js').read_text();data=json.loads(js.split('=',1)[1].rstrip().removesuffix(';'));episode=data['examples'][0];view='exterior';raw=episode['stages']['dino'][view];ema=episode['stages']['ema'][view];assert raw['explained']==ema['explained'];poses=[np.asarray(v['xyz'])for v in (raw,ema)];stack=np.concatenate(poses);minimum=stack.min(axis=0);maximum=stack.max(axis=0);pad=(maximum-minimum)*.06
    fig=plt.figure(figsize=(12.2,7.2),facecolor='white',layout='constrained');fig.get_layout_engine().set(h_pad=.11,hspace=.11);grid=fig.add_gridspec(3,6,height_ratios=(.61,1.68,.57));ticks=[0,episode['ticks']//2,episode['ticks']-1];colors=['#17675f','#a86618'];ink='#21353a'
    for j,t in enumerate(ticks):
        for camera in (0,1):
            ax=fig.add_subplot(grid[0,2*j+camera]);im=np.asarray(Image.open(root/'media'/f'e{episode["episode"]}'/f'{camera}_{t:04d}.webp'));ax.imshow(im);ax.axis('off');ax.set_title(('Exterior' if camera==0 else 'Wrist')+f' · t={t}',fontsize=9,color=ink)
    for n,(xyz,label,c) in enumerate(zip(poses,('Raw DINO','Causal EMA of DINO'),colors)):
        ax=fig.add_subplot(grid[1,n*3:n*3+3],projection='3d');ax.plot(*xyz.T,color=c,lw=1.7)
        for t in ticks:ax.scatter(*xyz[t],c=c,edgecolor='white',s=35,zorder=5);ax.text(*xyz[t],f'  {t}',fontsize=8)
        for i,(tag,lo,hi) in enumerate(zip(('PC1','PC2','PC3'),minimum-pad,maximum+pad)):
            getattr(ax,f'set_{"xyz"[i]}lim')(lo,hi);getattr(ax,f'set_{"xyz"[i]}label')(tag,fontsize=9,labelpad=-13);getattr(ax,f'set_{"xyz"[i]}ticks')([])
        ax.set_box_aspect(np.maximum(maximum-minimum,.01),zoom=.86);ax.view_init(21,-53);ax.set_title(label,fontsize=13,color=c,fontweight='bold')
    ax=fig.add_subplot(grid[2,:]);
    for sample,color,name in zip((raw,ema),colors,('Raw DINO','Causal EMA')):
        turns=np.asarray([np.nan if v is None else v for v in sample['bend']]);ax.plot(turns,color=color,label=f'{name} · median {np.nanmedian(turns):.0f}°',lw=1.4)
    ax.set(xlabel='Recorded control',ylabel='Turn (degrees)',xlim=(0,episode['ticks']-1),ylim=(0,180));ax.set_yticks([0,90,180]);ax.spines[['top','right']].set_visible(False);ax.legend(ncol=2,frameon=False,loc='upper right',fontsize=9);ax.grid(axis='y',alpha=.16)
    fig.suptitle(f'One physical motion, two sampled embedding trajectories\n“{episode["instruction"]}” · episode {episode["episode"]} · first three shared source PCs retain {100*sum(raw["explained"]):.1f}% of variation',fontsize=15,color=ink)
    for extension in ('png','pdf'):fig.savefig(root/('dino_trajectory.'+extension),dpi=170,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)


if __name__=='__main__':main()
