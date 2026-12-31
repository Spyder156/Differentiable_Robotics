"""Draw the trained signal path with actual paired LIBERO camera frames and validation errors."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

def main(root):
    out=root/'reader';out.mkdir(exist_ok=True)
    p=root/'native/11/spatial_t00_i19_nominal_parent_at8.npz'
    with np.load(p) as z:front,wrist=z['front'][0],z['wrist'][0]
    fig=plt.figure(figsize=(13.4,6.8),layout=None,facecolor='#fbfaf5')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    ink='#173738';muted='#446668';green='#daefe7';beige='#f3e8cf'
    def txt(x,y,s,size=11,**kw):ax.text(x,y,s,ha='left',va='center',fontsize=size,color=ink,**kw)
    def node(x,y,w,h,title,lines,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.006,rounding_size=.01',lw=1.3,ec='#819d95',fc=color))
        txt(x+.012,y+h*.70,title,12,fontweight='bold');txt(x+.012,y+h*.32,lines,10)
    def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.7,color=muted,mutation_scale=13))
    txt(.04,.94,'Measured motion as a residual input to OpenPI',22,fontweight='bold')
    txt(.04,.88,'Matched fixed-cadence continuation  •  38,400-update common parent  •  Five past observations  •  Two cameras',12)
    for x,im,label in [(.045,front,'Exterior'),(.142,wrist,'Wrist')]:
        ia=fig.add_axes([x,.605,.084,.17]);ia.imshow(im);ia.axis('off');txt(x,.59,label,10)
    txt(.045,.81,'Observed image pair',13,fontweight='bold')
    node(.27,.65,.216,.12,'Original visual prefix','16 spatial tokens per camera',beige)
    node(.27,.40,.216,.15,'Causal temporal mixer','Two views, instruction, measured\npose and gripper changes',green)
    node(.045,.35,.16,.12,'Previous motor plan','Two commands still queued',beige)
    node(.53,.61,.18,.15,'Zero-write update','Add conditioned residual\nto each camera’s tokens',green)
    node(.76,.61,.185,.15,'OpenPI flow motor','Ten ordered actions\nExecute eight, then replan',beige)
    node(.535,.36,.41,.12,'Plan-conditioned sensory objective','Proposed controls predict visual and robot change four ticks ahead.',green)
    arrow((.227,.70),(.265,.71));arrow((.227,.645),(.268,.51));arrow((.49,.71),(.524,.71));arrow((.495,.49),(.537,.61));arrow((.715,.685),(.755,.685));arrow((.21,.42),(.266,.45));arrow((.495,.46),(.53,.42));arrow((.853,.604),(.853,.487))
    txt(.045,.263,'What reached the motor',13,fontweight='bold')
    vals={}
    for arm in ('stock','residual','sensory'):
        rows=[json.loads((root/'runs'/f'{arm}_{s}'/'step4800.json').read_text()) for s in (11,22,33)]
        vals[arm]=np.mean([v['source']['arm_mae'] for v in rows])
    txt(.045,.192,'At update zero, all three seeds reproduced their original flow output exactly on 512 validation queries each.',11)
    txt(.045,.137,f"After 4,800 further updates, mean arm error was {vals['stock']:.4f} for continued stock, {vals['residual']:.4f} for the action-only residual and {vals['sensory']:.4f} with sensory supervision.",11)
    txt(.045,.071,'Real camera pair from spatial task 0, layout 19, first control. Future frames supply training targets only. Native whole-task outcomes are reported separately.',9)
    for ext in ('pdf','png'):fig.savefig(out/f'architecture.{ext}',dpi=155)
    plt.close(fig)
if __name__=='__main__':main(Path(sys.argv[1]))
