"""Illustrate how an invertible coordinate transform changes a robot trajectory's turns."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(root):
    e=json.loads((root/'example.json').read_text());audit=json.loads((root/'coordinate_metric.json').read_text())['summary']
    native=e['models']['INERTIA v1c · native metric'];white=e['models']['INERTIA v1c']
    fig=plt.figure(figsize=(12.5,6.5),layout='constrained');grid=fig.add_gridspec(2,6,height_ratios=[1.5,1.])
    ax=fig.add_subplot(grid[0,:2]);ax.imshow(Image.open(io.BytesIO(base64.b64decode(e['images'][len(e['images'])//2]))));ax.axis('off');ax.set_title('Same camera episode',loc='left',fontsize=11)
    for j,(entry,title) in enumerate([(native,'Retained native metric'),(white,'Whitened metric')]):
        a=fig.add_subplot(grid[0,2+2*j:4+2*j],projection='3d');v=np.array(entry['pc']);a.plot(*v.T,color=['#287775','#ba642e'][j],lw=1.8);a.scatter(*v[0],color='#426751',s=20);a.scatter(*v[-1],color='#b64024',s=24)
        a.set_title(title,fontsize=11);a.tick_params(labelsize=7);a.view_init(24,-49)
    ax=fig.add_subplot(grid[1,:]);x=np.arange(3);labels=['Full native token','17 × 32 retained PCs','Identical PCs, whitened']
    for key,label,col,offset in [('raw','Original DINO','#738e94',-.11),('inertia','INERTIA v1c','#b75729',.11)]:
        vals=np.array([audit[key+'_'+k]['macro'][1] for k in ['full_space','reduced_unwhitened_all','reduced_whitened_all']])
        ax.plot(x+offset,vals,'o-',lw=2.5,color=col,label=label)
        for xx,yy in zip(x+offset,vals):ax.annotate(f'{yy:.1f}°',(xx,yy),xytext=(0,8),textcoords='offset points',ha='center',color=col,fontweight='bold')
    ax.set_xlim(-.4,2.4);ax.set_ylim(0,125);ax.set_xticks(x,labels);ax.set_ylabel('Median adjacent bend (°)');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.legend(frameon=False,loc='lower left')
    fig.suptitle('The same retained visual information can produce very different turn angles',x=.02,ha='left',fontsize=18,fontweight='bold');fig.supxlabel('All 379 task-held-out demonstrations. Median angle aggregated within each episode, then within task; ten task means receive equal weight. The top trajectories use independently source-fitted three-coordinate displays.',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(root/('whitening_changes_geometry.'+ext),dpi=175,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

