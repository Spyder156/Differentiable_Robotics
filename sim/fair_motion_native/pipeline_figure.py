"""Create a publication-sized pipeline figure with genuine paired cameras, local turns and actions."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch
import numpy as np

from graphics import project_basis


INK='#1c3531';GREY='#50605b';GREEN='#267066';ORANGE='#bf5633';GRID='#bccdc6'


def figure(root,steps=9600,seed=11):
    tag=f'turn_{seed}_live';folder=root/'qualification'/str(steps)/'trials'/tag
    paths=sorted(folder.glob('*.npz'))
    if len(paths)!=6:return False
    name='spatial_t00_i07_nominal';target=folder/(name+'.npz')
    values=[]
    for path in paths:
        with np.load(path)as r:values.append(r['candidate_surface'][::5].astype('f').reshape(-1,96))
    mu,basis,frac=project_basis(values)
    with np.load(target)as d:
        cut=d['launch'];scores=d['candidate_replay'];candidate=d['candidate_tick'];threshold=d['candidate_threshold'];n=int(d['steps'])
        eligible=np.flatnonzero(np.isin(candidate,cut)&(candidate>=24)&(candidate<min(120,n)))
        ix=int(eligible[0]) if len(eligible) else len(candidate)//2;t=int(candidate[ix]);frame=int(np.searchsorted(d['frames'],t,side='right')-1)
        cam=d['rgb'][frame];wrist=d['wrist_rgb'][frame];ct=int(d['frames'][frame]);points=(d['candidate_surface'][ix].astype('f')-mu)@basis
        full=d['candidate_surface'][ix].astype('f');u=full[1]-full[0];v=full[2]-full[1];angle=np.degrees(np.arccos(np.clip(u@v/(np.linalg.norm(u)*np.linalg.norm(v)+1e-15),-1,1)))
        task=str(d['task_name']).strip().replace('_',' ')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(14.3,8.1));legend=fig.add_axes([0,0,1,1]);legend.set_xlim(0,1);legend.set_ylim(0,1);legend.axis('off')
    fig.text(.038,.946,'Learning when to replace an action plan',fontsize=26,weight='semibold',color=INK)
    fig.text(.040,.906,'Two synchronized views and the held action plan define a task-conditioned path through representation space.',fontsize=13,color=GREY)
    xs=[.04,.287,.536,.789];w=.173
    titles=['Observe','Encode each view','Mix observed history','Choose a duration']
    subtitles=['Two RGB streams at 20 Hz','Shared miniature INERTIA','Causal temporal attention','Free renewal, 3–20 controls']
    for x,title,sub in zip(xs,titles,subtitles):
        fig.text(x,.844,title,fontsize=15.5,weight='semibold',color=INK);fig.text(x,.814,sub,fontsize=9.7,color=GREY)
    for x in (.235,.483,.735):legend.add_patch(FancyArrowPatch((x,.683),(x+.035,.683),arrowstyle='-|>',mutation_scale=15,color=GREY,lw=1.5))
    for j,(im,label)in enumerate(((cam,'Exterior'),(wrist,'Eye in hand'))):
        ax=fig.add_axes([.04+j*.092,.627,.083,.153]);ax.imshow(im);ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_color(GRID)
        ax.set_xlabel(label,fontsize=8.6,color=GREY,labelpad=3)
    fig.text(.04,.566,'Measured hand pose, jaw opening\nand previous executed command',fontsize=10,color=INK,linespacing=1.45)
    sensor=fig.add_axes([.286,.628,.160,.142]);sensor.axis('off')
    colors=plt.cm.YlGnBu(np.linspace(.2,.86,17))
    for j in range(2):
        for k in range(17):
            ux=.03+(k%9)*.098;uy=.73-j*.41-(k//9)*.155
            sensor.add_patch(FancyBboxPatch((ux,uy),.073,.105,boxstyle='round,pad=.006,rounding_size=.012',facecolor=colors[k],edgecolor='none'))
    fig.text(.287,.566,'One scene token and 16 ordered\nregion tokens per camera, 32-D each',fontsize=10,color=INK,linespacing=1.45)
    a=fig.add_axes([.534,.627,.163,.150]);v=np.tril(np.ones((8,8)));a.imshow(np.ma.masked_where(v==0,v),cmap=matplotlib.colors.ListedColormap(['#46877a']),interpolation='none');a.set_xticks([]);a.set_yticks([])
    for i in np.arange(-.5,8.5):a.axvline(i,color='white',lw=.7);a.axhline(i,color='white',lw=.7)
    for spine in a.spines.values():spine.set_visible(False)
    fig.text(.536,.566,'8-frame local attention over a\n12-frame buffer yields 96-D states.',fontsize=10,color=INK,linespacing=1.45)
    ax=fig.add_axes([.788,.626,.163,.151]);ax.plot(points[:,0],points[:,1],c=GREEN,lw=2.3);ax.scatter(points[:,0],points[:,1],s=[30,44,58],c=['#b5c9c3',GREEN,ORANGE],zorder=3)
    for i,l in enumerate(('−4','−2','now')):ax.annotate(l,points[i,:2],xytext=(6,5),textcoords='offset points',fontsize=9,color=INK)
    ax.margins(.30,.24);ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.789,.566,'Plan-conditioned tangents + learned\ndirection give the request score.',fontsize=10,color=INK,linespacing=1.45)
    legend.plot([.04,.962],[.518,.518],color=GRID,lw=1)
    fig.text(.040,.473,'One native episode',fontsize=15.5,weight='semibold',color=INK)
    fig.text(.040,.444,task.capitalize(),fontsize=10.4,color=GREY)
    xx=fig.add_axes([.078,.215,.526,.186]);lo=max(0,t-27);hi=min(n-1,t+39);mask=(candidate>=lo)&(candidate<=hi)
    xx.plot(candidate[mask],scores[mask],c=GREEN,lw=1.3,marker='.',ms=4,label='Eligible clock scores');xx.axhline(threshold[ix],color=GREY,ls='--',lw=1,label='Frozen threshold')
    xx.axvline(t,color=ORANGE,ls=':',lw=1.7);xx.scatter([t],[scores[ix]],c=ORANGE,s=37,zorder=4)
    for moment in cut[(cut>=lo)&(cut<=hi)]:xx.axvline(moment,c=GREEN,alpha=.22,lw=1)
    xx.set_xlim(lo,hi);xx.set_xlabel('Native control tick (50 ms)',fontsize=9);xx.set_ylabel('Gate score',fontsize=9);xx.tick_params(labelsize=8)
    xx.spines[['top','right']].set_visible(False);xx.spines[['left','bottom']].set_color(GRID)
    xx.legend(loc='upper left',ncol=2,fontsize=7,frameon=False)
    fig.text(.661,.405,'Execute the next ordered command',weight='semibold',fontsize=13,color=INK)
    fig.text(.661,.324,'At a cut, ACT decodes 20 fresh commands.\nAt other ticks, the robot consumes its current plan.',fontsize=10.4,color=INK,linespacing=1.5)
    fig.text(.661,.232,f'At tick {t}, the actual 96-D turn measured {angle:.1f}°.\nThe score was {scores[ix]:.2f}; the threshold was {threshold[ix]:.2f}.',fontsize=10.4,color=GREY,linespacing=1.5)
    fig.text(.040,.106,'Native counterfactual',weight='semibold',fontsize=12.5,color=INK)
    fig.text(.203,.105,'Replay the other layout’s token durations on this instruction. At every borrowed cut the robot still decodes from its own live observations.',fontsize=10,color=INK)
    fig.text(.040,.049,f'ACT seed {seed} · {steps:,} source updates · source-validation layout 7 · photo tick {ct}. Local path uses two display PCs; the actual gate uses 96 coordinates.',fontsize=9,color=GREY)
    dest=root/'reader'/'figures';dest.mkdir(exist_ok=True,parents=True)
    for ext in ('png','pdf','svg'):fig.savefig(dest/f'pipeline_{steps}.{ext}',dpi=155)
    plt.close(fig)
    for ext in ('png','pdf','svg'):
        alias=dest/f'pipeline.{ext}';preferred=dest/f'pipeline_9600.{ext}'
        shutil.copyfile(preferred if preferred.is_file() else dest/f'pipeline_{steps}.{ext}',alias)
    (dest/f'pipeline_{steps}.json').write_text(json.dumps(dict(source=str(target.relative_to(root)),tick=t,photo=ct,angle=float(angle),
            score=float(scores[ix]),threshold=float(threshold[ix]),source_PCA_3d_fraction=frac,points_3d=points.tolist()),indent=2)+'\n')
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--steps',type=int,default=9600);a=p.parse_args();assert figure(a.root,a.steps)
