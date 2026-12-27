"""Render physically executed two-command plans from one prespecified start."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ACTIONS=('hold','close','+x','−x','+y','−y','+z')


def label(index):
    return f'{ACTIONS[index//7]} → {ACTIONS[index%7]}'


def render(root):
    key='composed_10_00_19'
    goal=23
    modes=('Desired goal','World, open loop','World, live midpoint','Nearest source effects')
    source=json.loads((root/'feedback/results.json').read_text())['results']['paired_11']
    row=next(x for x in source if x['key']==key)
    effect=json.loads((root/'counterfactual/templates/composed.json').read_text())['results']['16']
    choices=[goal,row['old'][goal],row['new'][goal],next(r['choice'][goal] for r in effect if r['key']==key)]
    with np.load(root/'composition/scenes'/(key+'.npz')) as d, np.load(root/'feedback/scenes'/(key+'.npz')) as m:
        initial=d['history'][-1];mid=m['rgb'];ends=d['endpoints'];q=d['state']
    fig,axes=plt.subplots(3,4,figsize=(12,8.9))
    fig.patch.set_facecolor('#fbfcf8');fig.subplots_adjust(left=.064,right=.994,top=.85,bottom=.104,wspace=.035,hspace=.032)
    fig.text(.065,.96,'Choosing two robot commands from a goal image',fontsize=22,fontweight='bold',color='#18383c')
    fig.text(.065,.92,'Same native initial state · seven choices per stage · ten held-out LIBERO-10 instructions in the full experiment',fontsize=11,color='#4c6264')
    for j,(name,index) in enumerate(zip(modes,choices)):
        panels=[initial,mid[index//7],ends[index]]
        for i,image in enumerate(panels):
            axes[i,j].imshow(image);axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
            for sp in axes[i,j].spines.values():sp.set_color('#b9c5c1');sp.set_linewidth(.6)
        axes[0,j].set_title(name+'\n'+label(index),fontsize=11,loc='left')
        err=np.linalg.norm(1000*(q[index,:3]-q[goal,:3]))
        jaw=abs(1000*((q[index,6]-q[index,7])-(q[goal,6]-q[goal,7])))
        axes[2,j].set_xlabel(f'Hand {err:.1f} mm  ·  Jaw {jaw:.1f} mm',fontsize=9)
    for i,title in enumerate(['Initial image','After 4 controls','After 8 controls']):axes[i,0].set_ylabel(title,fontsize=11)
    fig.text(.065,.035,'Prespecified first task and initialization, target sequence −x → +x. Frames are real simulator renders; endpoint errors are relative to the supplied image goal.',fontsize=9,color='#4c6264')
    for suffix in ('.pdf','.png'):fig.savefig(root/('two_command_planning'+suffix),dpi=170,bbox_inches='tight',facecolor=fig.get_facecolor())
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();render(a.root)

