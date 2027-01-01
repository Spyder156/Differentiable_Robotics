"""Plot the matched observational controls and paired native efficacy when available."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS=('#24645d','#a84924')

def render(base):
    data=json.loads((base/'sensor_scores.json').read_text())
    long=json.loads((base/'long_scores.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    ax=axes[0]
    labels=['Stereo images','Arm pose','Finger positions','Prior command']
    for i,(cond,color,label) in enumerate(zip(('normal','removed'),COLORS,('Prior available','Prior removed'))):
        ys=[data[cond][k]['arm_delta'] for k in ('0111','1011','1101','1110')]
        mean=np.array([r['mean'] for r in ys])
        lo,hi=np.array([r['instruction95'] for r in ys]).T
        ax.errorbar(mean,np.arange(4)+(i-.5)*.24,xerr=[mean-lo,hi-mean],color=color,fmt='o',ms=5,capsize=3,label=label)
    ax.axvline(0,color='#697579',lw=.9)
    ax.set(yticks=np.arange(4),yticklabels=labels,xlabel='Increase in arm-command MAE',title='Hold one signal after issuing the intention')
    ax.invert_yaxis();ax.legend(frameon=False,loc='upper right',fontsize=8)
    ax=axes[1]
    ls=long['per_seed']
    x=np.arange(10)
    vals={k:np.mean([ls[f'{k}_{s}'] for s in (11,22,33)],axis=0)[:,0] for k in ('normal','removed')}
    for i in range(10):ax.plot([x[i],x[i]],[vals['normal'][i],vals['removed'][i]],color='#ababab',lw=1.4,zorder=1)
    for c,n in zip(('normal','removed'),COLORS):ax.scatter(x,vals[c],s=28,c=n,zorder=2)
    ax.set(xticks=x,xlabel='Held LIBERO-10 instruction index',ylabel='Arm-command MAE',title='The prior helped on every excluded instruction')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.12)
    fig.suptitle('What replaces the previous applied action?',fontsize=16,fontweight='bold')
    fig.savefig(base/'matched_sensor_evidence.png',dpi=160)
    fig.savefig(base/'matched_sensor_evidence.pdf')
    plt.close(fig)
