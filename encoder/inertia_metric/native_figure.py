"""Export a paper figure of the first reserved native example and all paired fresh tasks."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def shifted(image):
    return np.pad(image,((0,0),(1,1),(0,0)),mode='reflect')[:,:image.shape[1]]


def run(root):
    directory=root/'physical/fresh';report=json.loads((directory/'report.json').read_text());summary=json.loads((directory/'summary.json').read_text());uid='fresh_spatial_2_9';row=next(r for r in report['scenes'] if r['key']==uid)
    with np.load(directory/'episodes'/f'{uid}.npz') as f:base=f['hold'][-1];frames=[base,f['close'][-1],f['translate'][-1],shifted(base)]
    width=72;diff=abs(frames[1].astype(float)-base).mean(-1);s=np.pad(np.maximum(diff-3,0),((1,0),(1,0))).cumsum(0).cumsum(1);score=s[width:,width:]+s[:-width,:-width]-s[width:,:-width]-s[:-width,width:];y,x=np.unravel_index(score.argmax(),score.shape)
    fig=plt.figure(figsize=(11.6,8.5),layout='constrained');grid=fig.add_gridspec(3,4,height_ratios=[1,1,.95]);colors={'pca192':'#69797a','metric':'#00785d','raw_dino':'#b67820','inertia_v1c':'#63508d'};names={'pca192':'Same-width PCA','metric':'Nuisance-aware metric','raw_dino':'DINOv2','inertia_v1c':'INERTIA v1c'};titles=['Hold open','Close jaw','Translate arm','Shift image one pixel'];axrow=[]
    for i,(title,img) in enumerate(zip(titles,frames)):
        ax=fig.add_subplot(grid[0,i]);ax.imshow(img);ax.add_patch(Rectangle((x,y),width,width,fill=False,edgecolor='#48dc9a',linewidth=1.7));ax.set_title(title,fontsize=12,weight='semibold',loc='left');ax.set_xticks([]);ax.set_yticks([])
        ax=fig.add_subplot(grid[1,i]);crop=img[y:y+width,x:x+width];area=base[y:y+width,x:x+width];pixels=crop if i==0 else np.clip(6*abs(crop.astype('int16')-area.astype('int16')),0,255).astype('uint8');ax.imshow(pixels,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('RGB crop' if i==0 else 'Absolute RGB difference ×6',fontsize=9)
    for event in [0,1]:
        ax=fig.add_subplot(grid[2,event*2:event*2+2]);ax.axhline(1,color='#759183',lw=.9,ls='--');ax.set_title(['Jaw closure','Lateral arm motion'][event]+' relative to image translation',fontsize=11,loc='left');ticks=[1,3,8]
        for key in names:
            values=summary['table'][key]['ratio'][event];ax.plot(ticks,values,marker='o',ms=4,lw=1.7,color=colors[key],label=names[key]);
        ax.set_xticks(ticks);ax.set_ylim(0,1.45);ax.grid(axis='y',alpha=.18);ax.set_xlabel('Native control ticks after the common prefix',fontsize=9);ax.set_ylabel('Median event / 1 px ratio',fontsize=9);ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=8)
        if event==0:ax.legend(ncol=2,loc='upper left',fontsize=7,frameon=False)
    fig.suptitle('Physical motion and image translation in the same visual stream',x=.02,ha='left',fontsize=17,weight='semibold');fig.supxlabel('Top rows: spatial task 2, native initialization 9, tick 8. Bottom row: all 16 independent fresh scene starts across eight task groups.\nThe ratio divides physical feature displacement by the median response to four one-pixel translations of the stationary stream.',fontsize=9,ha='left',x=.02)
    for ext in ('png','pdf','svg'):fig.savefig(root/f'native_example.{ext}',dpi=180,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
