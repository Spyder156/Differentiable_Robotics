"""Draw the full-space joint camera / ordered-action actor with an actual recorded frame."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

def draw(root):
    with np.load(root/'dec29_joint_pixels/feature_examples.npz') as f:
        img=f['rgb3'][4];grid=f['joint3_grid'][4]
    fig=plt.figure(figsize=(14,6.6),facecolor='white')
    ax=fig.add_axes((0,0,1,1));ax.set(xlim=(0,14),ylim=(0,6.6),aspect='auto');ax.axis('off')
    ink='#193538';line='#416469';sensor='#e8f2ee';motor='#edf2f7';loss='#f8f1e7'
    def box(x,y,w,h,fill):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.065,rounding_size=0.09',fc=fill,ec='#a3b9b6',lw=.9))
    def txt(x,y,text,size=11,bold=False,color=ink,center=False):
        ax.text(x,y,text,ha='center' if center else 'left',va='center',fontsize=size,color=color,weight='bold' if bold else 'normal',fontfamily='DejaVu Sans')
    def arrow(p,q,shade=line):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=13,lw=1.4,color=shade,shrinkA=2,shrinkB=1))
    def picture(pos,im):
        a=fig.add_axes((pos[0]/14,pos[1]/6.6,pos[2]/14,pos[3]/6.6));a.imshow(im,interpolation='nearest');a.axis('off')
    txt(.43,6.12,'Full-space action tokenization',22,True)
    txt(.43,5.67,'A causal observation trajectory determines when the motor issues its next ordered sequence.',12)
    specs=[(.45,2.92,2.12,2.17,sensor),(3.0,2.92,2.22,2.17,sensor),(5.69,2.92,2.32,2.17,sensor),(8.49,2.92,2.17,2.17,motor),(11.14,2.92,2.40,2.17,motor)]
    for s in specs:box(*s)
    txt(1.50,4.79,'Observations',12,True,center=True);picture((.75,3.40,1.49,1.15),img)
    txt(1.51,3.17,'Exterior RGB at tick t',9,center=True)
    txt(4.11,4.79,'INERTIA camera',12,True,center=True);picture((3.17,3.50,.82,.83),grid)
    txt(4.04,4.15,'CLS + 4×4 grid',9);txt(4.04,3.87,'256 + 16×128',9)
    txt(4.11,3.17,'2,304 visual coordinates',9,center=True)
    txt(6.85,4.79,'Causal mixer',12,True,center=True)
    txt(6.85,4.22,'Visual residual +',10,center=True);txt(6.85,3.91,'recurrent context',10,center=True)
    txt(6.85,3.43,r'$z_t=u_t+W h_t$',12,center=True);txt(6.85,3.13,'2,304 mixed coordinates',9,center=True)
    txt(9.57,4.79,'Geometric clock',12,True,center=True)
    txt(9.57,4.20,'Change between',10,center=True);txt(9.57,3.90,'successive tangents',10,center=True)
    txt(9.57,3.40,r'$\frac{1}{2}\|\hat v_t-\hat v_{t-1}\|$',14,center=True)
    txt(9.57,3.10,'All mixed coordinates',9,center=True)
    txt(12.34,4.79,'Ordered action token',12,True,center=True)
    txt(12.34,4.22,'18 × 7 command proposal',10,center=True);txt(12.34,3.90,'Held until renewal',10,center=True)
    txt(12.34,3.43,'Feedback adjusts each',9,center=True);txt(12.34,3.15,'applied arm + jaw action',9,center=True)
    for a,b in zip(specs,specs[1:]):arrow((a[0]+a[2]+.05,4.03),(b[0]-.08,4.03))
    box(.45,.43,4.78,1.54,sensor);txt(.68,1.61,'Additional mixer inputs',12,True)
    txt(.68,1.16,'Goal text, measured arm and finger state,',10);txt(.68,.81,'previous action and causal observation history.',10)
    ax.plot([5.30,6.84],[1.25,1.25],lw=1.3,color=line);arrow((6.84,1.24),(6.84,2.83))
    box(8.43,.43,5.11,1.54,loss);txt(8.67,1.61,'Training signal',12,True)
    txt(8.67,1.16,'Score all 24 commands under each of 13 possible',10);txt(8.67,.81,'renewal times. Weight losses by their causal probabilities.',10)
    arrow((10.11,2.02),(10.11,2.83),'#907343');arrow((12.42,2.02),(12.42,2.83),'#907343')
    txt(.46,2.55,'Execution budget: two issued tokens per 24 controls. Fresh camera and robot feedback arrive at every tick.',10,color='#526669')
    out=root/'dec29_joint_pixels'
    for ext in ('svg','pdf'):fig.savefig(out/('pipeline.'+ext),facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);draw(p.parse_args().root)
