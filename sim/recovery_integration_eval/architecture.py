"""Draw the tested architecture using three source-only LIBERO camera observations."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import read,save,digest


def draw(root):
    src=root/'analysis/native_source_cases.json';rows=read(src)
    chosen=next(r for r in sorted(rows,key=lambda r:r['id']) if r['task']=='object_6' and r['mode']=='nominal')
    raw=root/'native/source/branches'/(chosen['id']+'_carry.npz');out=root/'reader/evidence';out.mkdir(exist_ok=True,parents=True)
    with np.load(raw) as z:
        ts=z['frames'];e=chosen['early'];images=z['rgb']
        picks=[int(np.abs(ts-t).argmin()) for t in (0,e,chosen['late'])]
        photos=images[picks];times=ts[picks].tolist()
    fig,ax=plt.subplots(figsize=(15.5,7.15));fig.subplots_adjust(0,0,1,1)
    fig.patch.set_facecolor('#fcfbf7');ax.set_xlim(0,15.5);ax.set_ylim(0,7.15);ax.axis('off')
    ink='#193e37';teal='#006c5a';gray='#485e57';warm='#875029'
    def text(x,y,s,sz=12,color=ink,weight='normal',**kw):
        ax.text(x,y,s,ha='left',va='center',color=color,fontsize=sz,fontweight=weight,**kw)
    def box(x,y,w,h,face):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.014,rounding_size=.06',facecolor=face,edgecolor='#acc2b7',linewidth=1.2))
    def arrow(x,y,X,Y):
        ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=15,color=gray,linewidth=1.6))
    text(.40,6.81,'Where does a geometric action boundary enter the controller?',23,weight='bold')
    text(.40,6.30,'At each eligible control tick, the policy must decide whether to keep executing the queued commands.',13,gray)
    box(.4,2.80,3.19,3.03,'#f5f5ee');text(.60,5.52,'Observed history',16,weight='bold')
    for i,(im,t) in enumerate(zip(photos,times)):
        x=.61+i*.94;ax.imshow(im,extent=(x,x+.86,4.25,5.11),aspect='auto',zorder=2);text(x,4.07,f'tick {t}',9,gray)
    text(.60,3.72,'Exterior image → v1c (2,304)',11)
    text(.60,3.39,'Measured wrist pose + fingers',11)
    text(.60,3.06,'Last applied action + instruction',11)
    box(4.01,2.80,3.02,3.03,'#edf3ed');text(4.22,5.51,'ACT history mixer',16,weight='bold')
    text(4.22,4.97,'12 observed ticks → one',12);text(4.22,4.65,'current 192-D emission',12)
    text(4.22,4.12,'Nine successive emissions',12);text(4.22,3.80,'form a path in that space.',12)
    text(4.22,3.24,'Only observed prefixes enter.',10,gray)
    box(7.47,2.80,3.36,3.03,'#e2efe8');text(7.68,5.52,'Plan-conditioned gate',16,weight='bold')
    text(7.68,5.05,'Causal attention mixes the path,',11);text(7.68,4.74,'instruction, plan suffix and age.',11)
    text(7.68,4.26,'Signed turn',13,teal,'bold');text(7.68,3.96,'Turn across 192 axes, projected',10);text(7.68,3.71,'on one source-fitted direction.',10)
    text(7.68,3.36,'Matched alternatives',12,weight='bold');text(7.68,3.05,'Direct score · age · plan blinded',10,gray)
    box(11.24,2.80,3.86,3.03,'#f4ede4');text(11.46,5.51,'Choose the next controls',15,weight='bold')
    text(11.46,5.04,'Keep',13,warm,'bold');text(12.26,5.04,'Continue queued commands.',10)
    text(11.46,4.51,'Revise',13,warm,'bold');text(12.26,4.51,'Query ACT for a new plan.',10)
    text(11.46,4.13,'OR, in a separate actuator comparison',10,gray)
    text(11.46,3.67,'Retry',13,warm,'bold');text(12.26,3.67,'Invoke reference-assisted',10)
    text(12.26,3.38,'grasp recovery.',10);text(11.46,3.02,'Each future runs to goal or timeout.',10,gray)
    for x,y in [(3.59,4.01),(7.03,7.47),(10.83,11.24)]:arrow(x,4.42,y,4.42)
    box(.4,.49,14.70,1.83,'#f3f3eb');text(.62,2.01,'What the physical experiment teaches',16,weight='bold')
    text(.62,1.53,'Source calibration',11,teal,'bold');text(.62,1.12,'60 matched starts · 6 instructions',11)
    text(4.32,1.53,'Credit to the gate',11,teal,'bold');text(4.32,1.12,'Native goal return for early, late or carry',11)
    text(8.60,1.53,'Prospective test',11,teal,'bold');text(8.60,1.12,'90 starts · 9 instructions · 2 fresh layouts',11)
    text(.62,.72,'Two supplied opportunities per episode. The geometric score chooses among them. Separate ACT motor fits learn recovery commands on successful source trajectories.',9,gray)
    for ext in ('png','pdf'):fig.savefig(out/f'architecture.{ext}',dpi=170,facecolor=fig.get_facecolor())
    plt.close(fig);save(out/'architecture.json',dict(source_id=chosen['id'],file_sha256=digest(raw),actual_camera_ticks=times))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);draw(p.parse_args().root)
