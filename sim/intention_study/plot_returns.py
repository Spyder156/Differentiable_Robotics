"""Plot paired native endpoints with task-cluster uncertainty and source operating costs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from report_returns import H, SEEDS, load

NAMES = {'pg':'Terminal return', 'bc':'Demonstrations', 'prior':'Starting policy',
         'signed_live':'Signed turn', 'direct_live':'Current state', 'fixed_trained':'Fixed-ten training',
         'signed_fixed10':'Turn motor, fixed ten', 'signed_source_clock':'Turn motor, sampled time'}
COLORS = ['#136256','#3f6190','#9a592b','#756a98','#72766b']


def plot(root=H, joint=False):
    base=root/('return_gate' if joint else 'return')
    scores=load(base/'outcomes.json')
    (base/'figures').mkdir(exist_ok=True)
    group='all' if joint else 'reward_held'
    held=scores['panels'][group]
    arms=list(held['fits']['11'])
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.7),gridspec_kw={'width_ratios':[1,1.25]},layout='constrained')
    for i,mode in enumerate(arms):
        values=[held['fits'][str(s)][mode]['goals'] for s in SEEDS]
        axes[0].scatter(np.array(values)/held['unique_starts']*100,i+np.array([-.12,0,.12]),c=COLORS[i],
                        marker='o',s=40,edgecolor='white',linewidth=.65)
        axes[0].plot([min(values)/held['unique_starts']*100,max(values)/held['unique_starts']*100],[i,i],color=COLORS[i],lw=1)
    axes[0].set(yticks=range(len(arms)),yticklabels=[NAMES[a] for a in arms],xlabel='Whole-task success (%)',xlim=(-2,102),title='Same 44 held-out starts per fit')
    axes[0].invert_yaxis()
    contrasts=held['comparisons']
    labels=[]
    for i,(key,pair) in enumerate(contrasts.items()):
        a,b=key.split('_minus_')
        labels.append(f'{NAMES[a]} − {NAMES[b]}')
        p=pair['pooled'];c=np.array(p['task_cluster_ci'])*100;y=p['effect']*100
        axes[1].hlines(i,*c,lw=2.2,color='#3e5865')
        axes[1].plot(y,i,'o',color='#162d39')
    axes[1].axvline(0,ls=':',color='#767676',lw=1)
    axes[1].set(yticks=range(len(labels)),yticklabels=labels,xlabel='Paired difference (percentage points)',title='95% paired instruction-bootstrap intervals')
    axes[1].invert_yaxis()
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Learning when to open an intention' if joint else 'Terminal return versus matched demonstration updates',fontsize=16,fontweight='semibold')
    for ext in ['png','pdf']:fig.savefig(base/'figures'/('held.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.05),layout='constrained')
    for color,mode in zip(COLORS,['signed','direct'] if joint else ['pg']):
        goals=[];pairs=[];grads=[]
        for seed in SEEDS:
            folder=base/'training'/(f'{mode}_{seed}' if joint else f's{seed}')
            rows=[load(p)['result' if joint else 'pg'] for p in sorted(folder.glob('r??.json'))]
            goals.append([r['source_goals'] for r in rows]);pairs.append([r['discordant'] for r in rows])
            grads.append([r['gradient' if joint else 'grad']['motion'] for r in rows])
        for ax,data,label in zip(axes,[goals,pairs],['Whole-task goals per 12 trajectories','Pairs with different terminal returns (of 6)']):
            data=np.asarray(data)
            x=np.arange(data.shape[1])+1
            for values in data:ax.plot(x,values,color=color,alpha=.15,lw=1)
            ax.plot(x,data.mean(0),color=color,lw=2,label={'signed':'Signed turn','direct':'Current state','pg':'Fixed-ten issuer'}[mode])
            ax.set(xlabel='On-policy update batch',ylabel=label,xlim=(1,24))
            ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylim(-.1,12.2);axes[1].set_ylim(-.1,6.2);axes[0].legend(frameon=False)
    fig.suptitle('Measured supervision from independent same-start trajectories',fontsize=14)
    for ext in ['png','pdf']:fig.savefig(base/'figures'/('source.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--joint',action='store_true')
    plot(joint=parser.parse_args().joint)
