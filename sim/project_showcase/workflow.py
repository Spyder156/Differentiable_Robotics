"""Illustrate the tensors, temporal attention, geometric readout and executed action queue."""
import argparse
import base64
import hashlib
import io
import json
import math
import subprocess
from html import escape
from pathlib import Path

from architecture_figure import render_files

STUDY = Path("/media/raghav/HardDrive1/ActionTokenisation/fair_motion")
SOURCE = Path("feedback_repair/native/step43200_seed11/object_t06_i27_nominal_motion_turn_live.npz")
TICK = 50
INK, MUTED, GREEN, CORAL = "#163b38", "#47635f", "#167564", "#b95132"
PAPER, PALE, GRID = "#fffdf7", "#e1eee7", "#a6bfb2"


class Plate:
    def __init__(self, width, height):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img"><title>From visual patch embeddings to a geometric action boundary</title><defs>']
        for name, color in [('green',GREEN),('coral',CORAL),('ink',INK)]:
            self.parts.append(f'<marker id="{name}" viewBox="0 0 8 7" refX="7.2" refY="3.5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0 L8 3.5 L0 7 Z" fill="{color}"/></marker>')
        self.parts.append('</defs>')
        self.rect(0,0,width,height,PAPER)

    def rect(self,x,y,w,h,fill,stroke="none",radius=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}"/>')

    def text(self,x,y,s,size=15,color=INK,bold=False,anchor="start",serif=False):
        family = "DejaVu Serif" if serif else "DejaVu Sans"
        self.parts.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def path(self,d,color=GREEN,sw=2,arrow=None,fill="none",dash=""):
        marker = f' marker-end="url(#{arrow})"' if arrow else ''
        dashed = f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<path d="{d}" stroke="{color}" stroke-width="{sw}" fill="{fill}" stroke-linejoin="round" stroke-linecap="round"{marker}{dashed}/>')

    def circle(self,x,y,r,fill,stroke="none",width=1):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

    def image(self,x,y,size,uri):
        self.parts.append(f'<image x="{x}" y="{y}" width="{size}" height="{size}" xlink:href="{uri}"/>')

    def start(self,x,y):
        self.parts.append(f'<g transform="translate({x} {y})">')

    def end(self):
        self.parts.append("</g>")

    def save(self,path):
        path.write_text("".join(self.parts)+"</svg>")


def load_example(root):
    import numpy as np
    from PIL import Image
    with np.load(root/SOURCE) as run, np.load(root/"project_hd_source"/"feedback_repair"/SOURCE.parent.name/SOURCE.name) as hd:
        images=[]
        for axis,key in enumerate(("front","wrist")):
            idx=int(np.flatnonzero(hd[key+"_frames"]==TICK)[0])
            rgb=hd[key][idx]
            assert hashlib.sha256(rgb.tobytes()).hexdigest()==str(run["signatures"][TICK,axis])
            buf=io.BytesIO()
            Image.fromarray(rgb).save(buf,format="PNG")
            images.append("data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode())
        cuts=run["start"].tolist()
        index=cuts.index(TICK)
        queue=run["plans"][index]
        used=cuts[index+1]-TICK
        assert np.array_equal(queue[:used],run["a"][TICK:TICK+used])
        clip=json.loads((root/"project/media/replays.json").read_text())
        row=next(c for c in clip["cases"] if c["ours"]["source"]==SOURCE.name)
        threshold=row["ours"]["threshold"]
        assert row["ours"]["cutReasons"][index]=="geometric" and run["scores"][TICK]>threshold
        return dict(images=images,h=run["latent"][TICK].tolist(),queue=queue.tolist(),
                    cuts=cuts,index=index,used=used,score=float(run["scores"][TICK]),threshold=threshold)


def signed_color(value,limit):
    end=(25,116,96) if value>=0 else (188,82,49)
    t=min(abs(value)/limit,1)**.65
    return "#"+"".join(f"{round(a+(b-a)*t):02x}" for a,b in zip((247,245,231),end))


def column(d,x,y,values,w=17,height=12,limit=1):
    for j,v in enumerate(values):
        d.rect(x,y+j*height,w,height-1,signed_color(v,limit),"#bbc8bb")
    d.path(f"M{x-2} {y-2} h-3 v{len(values)*height+3} h3",MUTED,.9)
    d.path(f"M{x+w+2} {y-2} h3 v{len(values)*height+3} h-3",MUTED,.9)


def title(d,letter,name):
    d.text(0,19,letter,16,GREEN,True)
    d.text(31,20,name,23,INK,True)


def inputs(d,ex):
    title(d,"A","Encode the scene")
    for x,uri,label in zip((0,122),ex["images"],("Exterior","Wrist")):
        d.image(x,46,110,uri)
        for k in (1,2,3):
            at=k*27.5
            d.path(f"M{x+at} 46 v110 M{x} {46+at} h110","#e1f1e5",.75)
        d.text(x,178,label,14,MUTED)
    d.path("M241 105 h33",GREEN,2,"green")
    for j in range(3):
        column(d,285+j*16,64+j*7,[math.sin(j*5+k*2) for k in range(6)],10,10)
    d.text(305,178,"patches",13,MUTED,anchor="middle")
    d.text(0,219,"“Pick up the butter and place it in the basket.”",14,INK,serif=True)
    d.text(0,250,"Camera patches + goal + measured robot state",14,GREEN,True)
    d.text(0,275,"Each camera contributes 16 patch vectors.",15)
    d.text(0,297,"A goal- and state-conditioned readout",15)
    d.text(0,319,"forms one observation vector per frame.",15)


def mix(d,ex):
    title(d,"B","Mix across time")
    xs=[12,51,90,129,168]
    for j,x in enumerate(xs):
        # Input swatches depict vector structure. Pre-attention activations were not archived.
        vals=[math.cos(.8*j+1.32*k) for k in range(7)]
        column(d,x,84,vals,17,11)
        d.text(x+9,183,["−8","−6","−4","−2","0"][j],12,MUTED,anchor="middle")
        d.path(f"M{x+9} 79 Q{(x+192)/2:.1f} {19+j*8} 191 75",GRID,1.4)
    d.path("M193 76 Q217 79 229 99",GREEN,2,"green")
    d.text(91,204,"control offset",12,MUTED,anchor="middle")
    h=ex["h"]
    column(d,242,65,h[:4],57,20,2)
    for j,value in enumerate(h[:4]):
        d.text(270.5,80+j*20,f"{value:+.2f}",12,INK,True,"middle")
    d.text(270.5,161,"⋮",19,MUTED,anchor="middle")
    column(d,242,168,[h[-1]],57,20,2)
    d.text(270.5,183,f"{h[-1]:+.2f}",12,INK,True,"middle")
    d.text(270,47,"hₜ",21,GREEN,True,"middle",True)
    d.text(270,209,"64 entries",12,MUTED,anchor="middle")
    d.text(0,250,"Causal attention → enriched column vector",14,GREEN,True)
    d.text(0,275,"Five observations contribute to the current",15)
    d.text(0,297,"state. The numbered cells are recorded",15)
    d.text(0,319,"values of hₜ at control 50.",15)


def surface(u,v):
    return (68+226*u-49*v,174-37*u-58*v-19*u*u+12*math.sin(2.7*u+v))


def poly(points,close=False):
    return "M"+" L".join(f"{x:.2f} {y:.2f}" for x,y in points)+(" Z" if close else "")


def bend(d,ex):
    title(d,"C","Read the latent turn")
    for i in range(8):
        for j in range(5):
            u,v=i/8,j/5
            quad=[surface(u,v),surface(u+1/8,v),surface(u+1/8,v+1/5),surface(u,v+1/5)]
            d.path(poly(quad,True),"#b6cfc1",.8,fill=["#e1eee3","#d6e7dc","#e8f1e5"][((i//3)+j)%3])
    zv=[surface(.09,.57),surface(.50,.15),surface(.83,.9)]
    d.path(poly(zv[:2]),GREEN,4.4,"green")
    d.path(poly(zv[1:]),CORAL,4.4,"coral")
    for i,(x,y) in enumerate(zv):
        d.circle(x,y,4.4,PAPER,CORAL if i==2 else GREEN,1.7)
    for (x,y),label,offset in zip(zv,("z₁","z₂","z₃"),((-14,-10),(-3,23),(3,-13))):
        d.text(x+offset[0],y+offset[1],label,18,INK,True,serif=True)
    d.text(152,209,"Schematic projection",12,MUTED,anchor="middle")
    d.text(0,250,"Queued actions condition the three states",14,GREEN,True)
    d.text(0,275,"Compare successive unit tangents in 64D.",15)
    d.text(0,297,"Their signed change and the plan’s age",15)
    d.text(0,319,"set the score. The deadline also triggers a cut.",14)


def actions(d,ex):
    title(d,"D","Execute the chunk")
    d.text(34,57,"10 future controls →",14,MUTED)
    labels=["Δx","Δy","Δz","Rx","Ry","Rz","grip"]
    for j,s in enumerate(labels):
        d.text(29,86+j*13,s,12,MUTED,anchor="end")
    queue=ex["queue"]
    for i,action in enumerate(queue):
        column(d,41+i*23,75,action,w=16,height=13)
    end=41+(ex["used"]-1)*23+16
    d.path(f"M40 176 v6 H{end} v-6",GREEN,2)
    d.text((40+end)/2,203,"9 commands executed",14,GREEN,True,"middle")
    d.text(0,250,"One column = one arm + gripper command",14,GREEN,True)
    d.text(0,275,"Continue reads the next buffered column.",15)
    d.text(0,297,"Replan replaces the queue using the",15)
    d.text(0,319,"current visual tokens, instruction and hₜ.",15)


def event(d,ex,mobile=False):
    d.text(0,18,"Recorded boundary",20,INK,True)
    d.text(0,47,"Control 50 · butter into basket",15,MUTED)
    d.text(0,83,f'{ex["score"]:.3f}  >  {ex["threshold"]:.3f}',26,CORAL,True)
    d.text(0,109,"turn score",13,MUTED)
    d.text(124,109,"threshold",13,MUTED)
    x0,y0,scale=(0,170,8.6) if mobile else (355,48,28)
    cuts=ex["cuts"][ex["index"]-1:ex["index"]+4]
    for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
        x=x0+(a-cuts[0])*scale
        d.rect(x,y0,(b-a)*scale-2,24,[PALE,"#b85437","#458579",PALE][j])
        d.text(x,y0-9,a,13,MUTED)
    d.text(x0+(cuts[-1]-cuts[0])*scale,y0-9,cuts[-1],13,MUTED,anchor="end")
    if mobile:
        d.text(0,y0+49,"Replan at 59 replaces the final column.",14)
    else:
        d.text(x0,y0+52,"New queue at 50. The next replan at 59 replaces its final column.",14)
        d.text(x0,y0+77,"After each command, the cameras and robot state supply the next observation.",14,MUTED)


def make(root):
    ex=load_example(root.parent)
    figures=root/"figures"
    figures.mkdir(exist_ok=True)
    stages=[inputs,mix,bend,actions]
    d=Plate(1540,735)
    d.text(32,43,"How a learned turn becomes an action boundary",33,INK,True,serif=True)
    d.text(33,74,"Measured-motion OpenPI miniature  /  LIBERO observation, mixed state and motor output at the same control",16,MUTED)
    for i,(x,fn) in enumerate(zip([32,427,802,1190],stages)):
        d.start(x,111);fn(d,ex);d.end()
        if i<3:
            d.path(f"M{x+340} 241 h30",INK,2,"ink")
    d.path("M1490 447 v26 H18 V211 h10",GREEN,1.4,"green")
    d.rect(522,456,498,30,PAPER)
    d.text(771,477,"Apply one command  →  observe again  →  update hₜ",16,GREEN,True,"middle")
    d.rect(0,503,1540,161,"#edf2e9")
    d.start(34,524);event(d,ex);d.end()
    d.text(34,695,"TRAINING",14,GREEN,True)
    d.text(144,695,"Expert action sequence  →  ordered action loss  →  update the motor and mixed representation.",16)
    d.text(144,720,"A separate frozen-motor experiment credits timing using paired goal outcomes after continuing or replanning.",14,MUTED)
    d.save(figures/"workflow.svg")
    subprocess.run(["/usr/bin/python3",__file__,"--render",str(figures/"workflow.svg")],check=True)
    d=Plate(380,1816)
    d.text(18,35,"One control, step by step",24,INK,True,serif=True)
    for i,fn in enumerate(stages):
        y=68+i*345
        d.start(18,y);fn(d,ex);d.end()
        if i<3:d.path(f"M350 {y+304} v29",GREEN,1.8,"green")
    d.rect(0,1453,380,237,"#edf2e9")
    d.start(18,1467);event(d,ex,True);d.end()
    d.text(18,1721,"Training signal",17,GREEN,True)
    d.text(18,1751,"Expert sequences supervise the motor and mixer.",14)
    d.text(18,1775,"A separate frozen-motor experiment uses",14)
    d.text(18,1796,"paired outcomes to credit timing.",14)
    d.save(figures/"workflow-mobile.svg")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--project",type=Path,default=STUDY/"project")
    parser.add_argument("--render",type=Path)
    args=parser.parse_args()
    if args.render:render_files(args.render,1540,735)
    else:make(args.project)
