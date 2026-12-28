"""Publication figures use actual camera frames, vectors, cut times and native outcomes."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import numpy as np

BG='#fbfbf7';FG='#172b22';GREEN='#1d6950';PURPLE='#694a80';ORANGE='#aa5928'
def main(root):
    out=root/'figures';out.mkdir(exist_ok=True)
    normal=root/'test/spatial_1_13_11_geometry.npz'
    with np.load(normal) as n:
        camera=n['rgb'][0];path=n['mixed'][:40].astype(float);calls=n['calls'];t1=int(calls[1])
    plt.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#84978b'})
    fig,ax=plt.subplots(figsize=(13.5,5.4));fig.patch.set_facecolor(BG);ax.set_facecolor(BG);ax.set_position([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    def label(x,y,text,size=9,color=FG,weight='normal',**kw):ax.text(x,y,text,fontsize=size,color=color,fontweight=weight,va='center',**kw)
    def box(x,y,w,h,c):ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.001,rounding_size=.011',fc=c,ec='none'))
    def arrow(x,y,a,b,color='#658172',style='-'):ax.add_patch(FancyArrowPatch((x,y),(a,b),arrowstyle='-|>',mutation_scale=10,lw=1.3,linestyle=style,color=color))
    label(.025,.945,'Live action tokenization on a learned sensor trajectory',18,weight='bold')
    label(.025,.873,'NATIVE EXECUTION',9,GREEN,'bold');ax.plot([.155,.973],[.873,.873],lw=.8,color='#c8d2c9')
    box(.026,.51,.145,.305,'#e7efe6');label(.039,.778,'Observed at each tick',10,weight='bold')
    a=fig.add_axes([.044,.568,.067,.165]);a.imshow(camera);a.axis('off')
    label(.119,.664,'RGB\n+\nq, fingers,\nlast action',8);label(.039,.533,'Instruction stays fixed',8)
    box(.205,.51,.172,.305,'#dfebe5');label(.217,.778,'Causal sensor mixer',10,weight='bold')
    label(.217,.711,'Frozen DINO → predictive\n17 × 32 visual features',8.5);label(.217,.624,'Trainable visual adapter and\ntemporal residual over ACT codes',8.2)
    label(.217,.541,'Mixed state  mₜ ∈ ℝ¹⁹²',10,GREEN,weight='bold')
    box(.411,.51,.162,.305,'#ebe5f0');label(.422,.778,'Full-vector turn',10,weight='bold')
    h=path-path.mean(0);u,s,v=np.linalg.svd(h,full_matrices=False);p=h@v[:2].T
    a=fig.add_axes([.429,.603,.083,.118]);a.plot(p[:,0],p[:,1],color=PURPLE,lw=1);cut=calls[calls<len(p)];a.scatter(p[cut,0],p[cut,1],c=ORANGE,s=15);a.axis('off')
    label(.519,.660,'real\nprojection',7,PURPLE);label(.422,.551,'½[1 − cos(Δmₜ, Δmₜ₋₁)]',9,PURPLE,'bold')
    box(.607,.51,.162,.305,'#f0e7d8');label(.619,.778,'Issue one token',10,weight='bold')
    label(.619,.7,'ACT history → full-rank\nordered action chart',9);label(.619,.619,'140 coordinates\n20 control offsets × 7 axes',8.7,ORANGE,'bold');label(.619,.537,'All coordinates retained',8)
    box(.801,.51,.17,.305,'#dceae8');label(.815,.778,'Decode and apply',10,weight='bold')
    label(.815,.70,'Ordered token at its age',9);label(.815,.625,'+ bounded correction from\ncurrent − issue-time state',8.2);label(.815,.541,'6 arm controls + gripper',9,GREEN,'bold')
    for a,b in [(.171,.205),(.377,.411),(.573,.607),(.769,.801)]:arrow(a,.661,b,.661)
    ax.plot([.29,.29,.884],[.51,.458,.458],lw=1.25,color=GREEN);arrow(.884,.458,.884,.51,GREEN);label(.469,.454,'fresh mixed observation between queries',8,GREEN,backgroundcolor=BG)
    label(.025,.375,'SUPERVISED TRAINING',9,PURPLE,'bold');ax.plot([.193,.971],[.375,.375],lw=.8,color='#c8d2c9')
    box(.026,.10,.28,.216,'#edece5');label(.039,.275,'1,183 demonstrations',10,weight='bold');label(.039,.202,'For each 20-control window, compare a second\nlaunch at every legal offset from 6 through 14.',8.5)
    box(.358,.10,.262,.216,'#ece6ef');label(.371,.275,'Nine ordered imitation costs',10,weight='bold');label(.371,.202,'Marginalize per-offset losses using the causal\nboundary probabilities in the geometric model.',8.5)
    box(.674,.10,.296,.216,'#e5ece5');label(.687,.275,'Credit through the executed action prediction',9.6,weight='bold');label(.687,.202,'Updates the visual adapter, mixer, token encoding,\nordered decoder and feedback. No terminal reward.',8.4)
    arrow(.308,.213,.356,.213);arrow(.622,.213,.673,.213)
    label(.026,.051,'Warm ACT, initial predictive visual network and DINO weights remain frozen. Each complete 20-tick deployment block uses exactly two planner calls.',8,'#4b6054')
    for ext in ('svg','pdf'):fig.savefig(out/f'architecture.{ext}',facecolor=BG)
    plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(12.5,4.9));fig.patch.set_facecolor(BG)
    for j,key in enumerate(['geometry','geometry_previous']):
        with np.load(root/'test'/f'spatial_1_13_11_{key}.npz') as d:
            frames=d['frames'];steps=int(d['steps']);first_recorded=((t1+11)//12)*12;times=[0,first_recorded,first_recorded+24,first_recorded+60,steps]
            for i,tick in enumerate(times):
                z=np.searchsorted(frames,min(tick,steps),side='right')-1;axis=axes[j,i];axis.imshow(d['rgb'][z]);axis.set_xticks([]);axis.set_yticks([])
                if i==0:axis.set_ylabel('Fresh token' if j==0 else 'Previous token',fontsize=10,fontweight='bold')
                axis.set_title(('Terminal · ' if i==4 else '')+str(int(frames[z]))+(' · goal' if i==4 and d['success'] else ' · timeout' if i==4 else ''),fontsize=9)
    fig.suptitle('Fresh and repeated action tokens from one matched physical start',x=.02,y=.99,ha='left',fontsize=16,fontweight='bold',color=FG)
    fig.subplots_adjust(left=.06,right=.99,top=.83,bottom=.10,wspace=.06,hspace=.24)
    fig.text(.02,.035,f'First enrolled spatial task, initialization 13, fit 11. The second query occurred at step {t1}. Images show the most recent recorded camera frame at each selected control.',fontsize=8,color='#455a4e')
    fig.savefig(out/'counterfactual.png',dpi=130,facecolor=BG);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
