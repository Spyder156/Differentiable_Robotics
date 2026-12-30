"""Create one publication-sized vector architecture plate with genuine synchronized source frames."""
import io,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation');OUT=ROOT/'fair_motion/reader';D=ROOT/'data/libero_subset';INK='#192b35';SOFT='#5b6c76';TEAL='#007d74';BLUE='#35648b';OCHRE='#926200'


def fig():
    OUT.mkdir(parents=True,exist_ok=True);f=plt.figure(figsize=(15,7.8),facecolor='white');ax=f.add_axes([0,0,1,1]);ax.set_xlim(0,15);ax.set_ylim(0,7.8);ax.axis('off')
    def text(x,y,s,size=10,**kw):ax.text(x,y,s,fontsize=size,color=kw.pop('color',INK),va=kw.pop('va','center'),ha=kw.pop('ha','left'),**kw)
    def box(x,y,w,h,face,edge='#b9c6c9',rad=.10):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=.02,rounding_size={rad}',facecolor=face,edgecolor=edge,linewidth=1.15))
    def arrow(x,y,X,Y,c=SOFT,style='-'):
        ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=12,color=c,lw=1.3,linestyle=style,shrinkA=2,shrinkB=2))
    text(.4,7.46,'A learned visual path sets the duration of an ordered robot action plan',21,weight='bold')
    text(.42,7.08,'Two camera views enter the same trainable image encoder. Task, robot state and the active plan give an embedding turn its meaning.',12,color=SOFT)
    boundaries=[(.42,3.1,2.55,3.48,'#f8fafb'),(3.25,3.1,2.65,3.48,'#eff7f6'),(6.23,3.1,2.63,3.48,'#eff4f8'),(9.18,3.1,2.51,3.48,'#edf6f5'),(12.0,3.1,2.58,3.48,'#fbf6e9')]
    for x,y,w,h,bg in boundaries:box(x,y,w,h,bg)
    for x,s in [(0.59,'Two observed views'),(3.4,'Spatial INERTIA'),(6.38,'Causal mixer'),(9.33,'Boundary readout'),(12.15,'Ordered motor')]:text(x,6.28,s,13,weight='bold')
    tab=pq.read_table(D/'data/chunk-000/episode_000388.parquet',columns=['image','wrist_image','state','actions','task_index']).to_pydict();tick=25
    for j,(k,label)in enumerate((('image','Exterior'),('wrist_image','Wrist'))):
        im=Image.open(io.BytesIO(tab[k][tick]['bytes'])).convert('RGB');im.save(OUT/('architecture_'+label.lower()+'.webp'),quality=91)
        a=f.add_axes([(.59+1.13*j)/15,4.55/7.8,1.02/15,1.02/7.8]);a.imshow(im);a.axis('off');text(.59+1.13*j,4.36,label,10)
    text(.59,3.78,'Paired RGB at control $t$',10);text(.59,3.44,'12 observed controls',10,color=SOFT)
    for row in range(4):
        for col in range(4):
            v=(row+col)%4;ax.add_patch(Rectangle((3.45+col*.22,5.03-row*.22),.19,.19,facecolor=('#81b7ac','#b0d2c8','#4c988b','#d2e4de')[v],ec='white',lw=.3))
    ax.add_patch(Rectangle((4.52,4.70),.35,.35,facecolor='#35648b'));text(5.0,4.91,'CLS',9,color=BLUE)
    text(3.40,5.83,'Shared weights across views',9.3,color=SOFT);text(3.40,3.95,'16 spatial cells + 1 global',10);text(3.40,3.59,'32 coordinates per token',10);text(3.40,3.32,'Camera learns from action loss',8.6,color=TEAL)
    text(6.39,5.86,'Instruction + measured state',9.4,color=SOFT);text(6.39,5.53,'+ previous applied command',9.4,color=SOFT)
    for t in range(5):
        ax.add_patch(Rectangle((6.45+t*.41,4.71),.28,.34,facecolor=('#cadae7','#acc3d6','#8aaac1','#648da8','#35648b')[t],edgecolor='none'))
    text(6.40,4.37,'Earlier observations → current',9.6)
    text(6.40,3.91,'Task-conditioned spatial pooling',9.5);text(6.40,3.61,'Bounded temporal attention',9.5);text(6.40,3.33,'96-D enriched state $h_t$',9.4,color=BLUE)
    text(9.34,5.83,'Held command sequence + age',9.1,color=SOFT)
    coords=np.array([[9.5,4.72],[10.14,4.77],[10.59,5.22]]);ax.plot(coords[:,0],coords[:,1],'.-',color=TEAL,lw=2.5,ms=8);text(10.84,5.0,'Turn',9.5,color=TEAL)
    text(9.34,4.34,'Read two successive tangents',9.5);text(9.34,3.99,'Signed orientation or ordinary',9.4);text(9.34,3.7,'turn magnitude in all 96 axes',9.4);text(9.34,3.34,'One calibrated launch threshold',8.9,color=TEAL)
    text(12.16,5.85,'A paid query predicts 20',9.6,color=SOFT);text(12.16,5.52,'ordered 7-D controls.',9.6,color=SOFT)
    for i in range(9):ax.add_patch(Rectangle((12.18+i*.22,4.76),.18,.29,facecolor=('#af8424'if i<4 else'#e5d6a9'),edgecolor='none'))
    text(12.16,4.30,'Launch → replace held plan',9.6);text(12.16,3.94,'Continue → take next command',9.4);text(12.16,3.49,'Apply arm + gripper at each tick',8.9,color=OCHRE)
    for x,X in [(2.99,3.22),(5.94,6.19),(8.9,9.15),(11.73,11.98)]:arrow(x,4.74,X,4.74)
    box(.44,.67,14.14,2.11,'#fafafa');text(.65,2.49,'Recorded example',12.2,weight='bold');text(2.72,2.49,'A real 90-control validation episode. Boundaries from the 2,400-update signed model, seed 11.',10.2,color=SOFT)
    cuts=json.loads((ROOT/'fair_motion/math_and_credit.json').read_text())['stream']['raw_live_launch'];dur=np.diff(cuts+[90]);x0=.78;scale=13.41/90
    for j,(c,n)in enumerate(zip(cuts,dur)):
        x=x0+c*scale;ax.add_patch(Rectangle((x,1.46),n*scale-.015,.5,facecolor=('#267a77','#9bc2b6')[j%2],edgecolor='white',linewidth=.6));
        if n>=4:text(x+n*scale/2,1.71,str(n),9.2,ha='center',color='white'if j%2==0 else INK,weight='bold')
    for step in range(0,91,10):text(x0+step*scale,1.23,str(step),8.6,color=SOFT,ha='center')
    text(.66,.91,'Each rectangle is one actual plan. The number is its executed length; the final segment ends with the recording.',9.6,color=SOFT)
    text(.43,.34,'The block diagram shows learned timing. The matched periodic and direct-readout controls share the observed inputs and training windows. Separate source-fork trials supply native task rewards.',9,color=SOFT)
    f.savefig(OUT/'architecture.pdf',bbox_inches='tight',pad_inches=.04);f.savefig(OUT/'architecture.png',dpi=170,bbox_inches='tight',pad_inches=.04);plt.close(f)

if __name__=='__main__':fig()
