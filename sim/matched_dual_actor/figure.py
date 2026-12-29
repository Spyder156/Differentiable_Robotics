"""Draw the scientific architecture using an actual synchronized held-out camera pair."""
import argparse
import io
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pyarrow.parquet as pq
from PIL import Image


def draw(h):
    out=h/'matched_dual_actor';fig=plt.figure(figsize=(14.2,5.5),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,14.2);ax.set_ylim(0,5.5);ax.axis('off')
    ink='#172f39';teal='#167976';gray='#587078'
    def text(x,y,s,size=10,weight='normal',color=ink,ha='left'):
        ax.text(x,y,s,fontsize=size,fontweight=weight,color=color,va='center',ha=ha,linespacing=1.25,fontfamily='DejaVu Sans')
    def box(x,y,w,hh,title,body,fc='#eff5f3',edge='#adc4be'):
        ax.add_patch(FancyBboxPatch((x,y),w,hh,boxstyle='round,pad=0.02,rounding_size=.09',facecolor=fc,edgecolor=edge,lw=1.2))
        text(x+.12,y+hh-.26,title,11,'bold');text(x+.12,y+hh/2-.12,body,9.2)
    def arrow(points,color=gray,style='-'):
        for a,b in zip(points[:-2],points[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],color=color,linewidth=1.3,linestyle=style)
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=12,
            linewidth=1.35,color=color,linestyle=style,shrinkA=0,shrinkB=2))
    text(.20,5.13,'Matched two-camera action tokenization',21,'bold')
    text(.23,4.70,'Causal data flow during execution',11,'normal',teal)
    source=h/'data/libero_subset/data/chunk-000/episode_000388.parquet'
    parts=pq.read_table(source,columns=['image','wrist_image']).slice(12,1).to_pydict()
    for key,y,label in [('image',3.24,'Exterior'),('wrist_image',1.85,'Wrist')]:
        im=Image.open(io.BytesIO(parts[key][0]['bytes'])).convert('RGB')
        ax.imshow(im,extent=(.26,1.18,y,y+.92),aspect='auto',zorder=3)
        text(1.28,y+.47,label,10,'bold')
    box(2.22,2.24,1.88,1.87,'Shared INERTIA','Frozen image encoder\n1 global + 16 patches\n32 PCA coordinates\nper token and view')
    arrow([(1.9,3.70),(2.04,3.70),(2.04,3.55),(2.21,3.55)])
    arrow([(1.9,2.31),(2.04,2.31),(2.04,2.80),(2.21,2.80)])
    box(4.48,2.24,1.99,1.87,'Visual attention','Separate projections\nfor the two views\n\nTask + robot state\nquery regional tokens')
    arrow([(4.11,3.16),(4.46,3.16)])
    box(2.23,.56,3.77,.97,'Observed context','Instruction · measured arm and fingers\nPrevious command actually applied',fc='#f7f7f3',edge='#c7cdc3')
    arrow([(5.51,1.54),(5.51,2.21)])
    box(6.86,2.24,1.93,1.87,'Temporal mixer','8-frame causal\nattention\n\n96-dimensional\nstate at each tick')
    arrow([(6.48,3.16),(6.84,3.16)])
    box(9.21,3.20,2.12,1.04,'Action decoder','At a launch, predict\n20 ordered commands')
    box(9.21,1.52,2.12,1.12,'Timing rule','Fixed ten, direct gate,\nor signed turn in 96D',fc='#fcf3e9',edge='#d9ae76')
    arrow([(8.80,3.17),(8.99,3.17),(8.99,3.75),(9.20,3.75)])
    arrow([(8.80,3.17),(8.99,3.17),(8.99,2.05),(9.20,2.05)])
    box(11.95,3.20,1.99,1.04,'Held action plan','Apply one native arm\nand gripper command')
    arrow([(11.35,3.75),(11.93,3.75)])
    arrow([(12.66,3.18),(12.66,2.22),(11.36,2.22)],teal)
    text(12.00,1.95,'Current plan + age',8.5,'normal',teal)
    arrow([(10.28,2.66),(10.28,3.19)],'#996625');text(10.40,2.91,'launch',8,'normal','#996625')
    text(6.86,.96,'Training-only credit',10,'bold',teal)
    text(6.86,.51,'Each potential second launch is scored by the remaining ordered-action error.\nThe separate native-return study uses paired simulator goals.',9.1)
    for ext in ('svg','png'):fig.savefig(out/('architecture.'+ext),dpi=170,facecolor='white',bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('hdd',type=Path);draw(a.parse_args().hdd)
