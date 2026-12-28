"""Export a paper-format project architecture with actual camera tokens and renderer supervision."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

def run(root):
    fig=plt.figure(figsize=(13.6,7.0),facecolor="#fbfaf6");ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    ink="#123039";mut="#536867";sea="#006b65";coral="#aa4c31";line="#b9c9c6"
    def txt(x,y,text,size=9,color=ink,weight="normal",va="center"):
        ax.text(x,y,text,ha="left",va=va,fontsize=size,color=color,fontfamily="DejaVu Sans",weight=weight,linespacing=1.35)
    def box(x,y,w,h,face="#fffefa"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.005,rounding_size=.007",facecolor=face,edgecolor=line,lw=1))
    def arrow(a,b,**kwargs):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=11,color=kwargs.pop("color",sea),lw=1.3,shrinkA=0,shrinkB=0,**kwargs))
    def pic(x,y,w,h,img):
        q=fig.add_axes([x,y,w,h]);q.imshow(img,interpolation="nearest");q.set_xticks([]);q.set_yticks([])
        for sp in q.spines.values():sp.set_linewidth(.55);sp.set_color(line)
    data=np.load(root/"results/display/held_instruction.npz");rgb=data["rgb"];grid=data["original_grid"][0,10]
    txt(.025,.955,"From physical motion to action tokens",24,weight="bold")
    txt(.026,.902,"Project architecture and native representation tests",11,mut)
    ax.plot([.025,.974],[.86,.86],color=ink,lw=1.3)
    col=[.026,.276,.525,.775];w=.199;yt=.49;ht=.31
    for x in col:box(x,yt,w,ht)
    names=["Observe","Encode motion","Mix context","Act"]
    for i,(x,n) in enumerate(zip(col,names)):
        txt(x+.012,.767,str(i+1)+"   "+n,13,weight="bold")
        if i<3:arrow((x+w+.009,.645),(col[i+1]-.009,.645))
    pic(.034,.601,.080,.143,rgb[4]);pic(.125,.601,.080,.143,rgb[10])
    txt(.040,.575,"t − Δt",8,mut);txt(.137,.575,"t",8,mut)
    txt(.038,.535,"Exterior RGB, timestamps\nand applied command history",8.5)
    pic(.286,.609,.073,.132,grid)
    txt(.368,.690,"INERTIA",11,sea,"bold");txt(.368,.646,"1 global token\n16 local tokens",8.5)
    txt(.286,.551,"Estimate finite displacement or correct\na predicted state from the new image.",8.2)
    txt(.537,.696,"Causal action mixer",10.8,sea,"bold")
    txt(.537,.620,"Condition on the instruction,\nmeasured gripper and robot state.\nTemporal context changes the\nenriched embedding trajectory.",8.5)
    txt(.537,.524,"Per-frame enriched state",8.3,mut)
    txt(.787,.697,"Action readout",10.7,sea,"bold")
    txt(.787,.619,"Dense action, fixed horizon, or\nvariable-duration destination.\nA candidate boundary is evaluated\nafter context has been mixed.",8.4)
    txt(.787,.526,"Action / terminal outcome loss",8.3,mut)
    arrow((.875,.477),(.366,.477),color=coral,linestyle=(0,(3,3)));txt(.453,.454,"Downstream credit can update the mixer and trainable camera",8.3,coral)
    txt(.026,.391,"Physical measurements used in this camera study",13,weight="bold")
    mats=sorted((root/"images").glob("newtask_flow.webp"));d=Image.open(mats[0]).convert("RGB") if mats else rgb[15]
    ss=[[.026,d,"Same material point","Native depth and rigid transforms\nidentify moving surfaces and occlusions."],
        [.353,Image.open(root/"images"/"newtask_extrinsic.webp").convert("RGB"),"Same physical instant","A small native camera translation and\none-pixel digital twins isolate image nuisance."],
        [.679,Image.open(root/"images"/"servo_goal.webp").convert("RGB"),"Goal-directed control","Give the controller an exterior goal image.\nMeasure actual hand and finger distance."]]
    for x,im,title,desc in ss:
        box(x,.158,.295,.192,face="#edf3ef");pic(x+.009,.182,.090,.142,im)
        txt(x+.107,.293,title,9.1,sea,"bold");txt(x+.107,.237,desc,7.4)
    ax.plot([.025,.974],[.127,.127],color=line,lw=.8)
    txt(.026,.091,"Top: proposed action-tokenizer pipeline. Bottom: measured camera targets and closed-loop tests. Full manipulation success is evaluated in a separate policy study.",8,mut)
    for ext in ("svg","pdf","png"):fig.savefig(root/("architecture."+ext),bbox_inches="tight",pad_inches=.08,dpi=175,facecolor=fig.get_facecolor())
    plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();run(a.root)
