"""Plot held-out teacher/student launch confusion beside one predetermined camera sequence."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def run(root,data):
    result=root/'results';summary=json.loads((result/'summary.json').read_text());records=[json.loads((result/f'seed{s}.json').read_text()) for s in (11,22,33)];camera=np.load(data/'frames224/all_img.npy',mmap_mode='r');offset={r['ep']:r['start'] for r in json.loads((data/'frames224/index.json').read_text())};ex=np.load(result/'splits_s11.npz');ep,t,base=ex['info'][0];start=offset[int(ep)]+int(base);fig=plt.figure(figsize=(11.4,8.1),layout='constrained');grid=fig.add_gridspec(2,4,height_ratios=[1.6,.85]);labels=[('free','geometry','Direct teacher → geometric student'),('geometry','free','Geometric teacher → direct student')];cmap=plt.get_cmap('viridis')
    for index,(old,new,label) in enumerate(labels):
        key=old+'_cross';conf=sum(np.array(r[key]['micro']['confusion']) for r in records);mask=conf.sum(1,keepdims=True);freq=np.divide(conf,mask,out=np.zeros_like(conf,dtype=float),where=mask>0);ax=fig.add_subplot(grid[0,2*index:2*index+2]);im=ax.imshow(freq,vmin=0,vmax=1,cmap=cmap,origin='lower',extent=[4.5,15.5,4.5,15.5]);ax.plot([5,15],[5,15],ls=':',color='white',lw=.8);ax.set_xticks([5,7,9,11,13,15]);ax.set_yticks([5,7,9,11,13,15]);ax.set_xlabel('Student second-launch tick');ax.set_ylabel('Teacher second-launch tick');mx=summary['table'][key];ax.set_title(label+'\n'+f"Exact {100*mx['exact']:.1f}% · marginal chance {100*mx['chance']:.1f}%",loc='left',fontsize=12);fig.colorbar(im,ax=ax,fraction=.044,pad=.02,label='Fraction of teacher row')
        t1=int(ex[old][0]);t2=int(ex[old+'_to_'+new][0]);
        for j,(k,name) in enumerate([(t1,'Teacher'),(t2,'Student')]):
            view=fig.add_subplot(grid[1,index*2+j]);view.imshow(camera[start+k]);view.set_title(f'{name} launch · tick {k}',fontsize=11);view.set_xticks([]);view.set_yticks([])
    fig.suptitle('Can one causal boundary rule reproduce another?',fontsize=17,weight='semibold',x=.02,ha='left');fig.supxlabel('Confusions sum three frozen seeds on 4,896 held-out blocks and are normalized per teacher phase. The compulsory deadline is tick 15.\nCamera row: the first twenty-step block of the first held-out demonstration, seed 11. All methods use exactly two planner calls.',fontsize=9,x=.02,ha='left')
    for kind in ['pdf','png','svg']:fig.savefig(root/f'decision_distillation.{kind}',dpi=170,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('data',type=Path);a=p.parse_args();run(a.study,a.data)
