"""Build the four-panel scientific architecture plate from an archived OpenPI rollout."""
import argparse
import base64
import hashlib
import io
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

FIG = Path("/media/raghav/HardDrive1/ActionTokenisation/fair_motion")
SOURCE = Path("feedback_repair/native/step43200_seed11/object_t06_i27_nominal_motion_turn_live.npz")
INK, TEAL, RUST, MUTED = "#123436", "#19766c", "#b65940", "#486465"
CREAM, EDGE, PALE, GOLD = "#faf9f4", "#c8d1c8", "#e3eee6", "#987041"
W, H = 1536, 820


def tag(parent, name, **attrs):
    return ET.SubElement(parent, name, {k.replace("_", "-"):str(v) for k,v in attrs.items()})


def label(parent, x, y, value, size=17, fill=INK, weight=400, anchor="start", spacing=None):
    style = dict(x=x, y=y, fill=fill, font_family="Lato, DejaVu Sans, sans-serif", font_size=size,
                 font_weight=weight, text_anchor=anchor)
    if spacing is not None:
        style["letter_spacing"] = spacing
    tag(parent, "text", **style).text = value


def line(p, x, y, xx, yy, color=EDGE, width=1, **kw):
    return tag(p,"line",x1=x,y1=y,x2=xx,y2=yy,stroke=color,stroke_width=width,**kw)


def rect(p,x,y,w,h,fill,stroke="none",radius=0,width=1):
    return tag(p,"rect",x=x,y=y,width=w,height=h,fill=fill,rx=radius,stroke=stroke,stroke_width=width)


def dot(p,x,y,r,fill,stroke="none",width=1):
    return tag(p,"circle",cx=x,cy=y,r=r,fill=fill,stroke=stroke,stroke_width=width)


def path(p,d,color,width=2,fill="none",**kw):
    return tag(p,"path",d=d,stroke=color,stroke_width=width,fill=fill,stroke_linejoin="round",
               stroke_linecap="round",**kw)


def arrow(p,x,y,xx,yy,color=TEAL):
    line(p,x,y,xx,yy,color,2,marker_end="url(#end-"+("teal" if color==TEAL else "ink")+")")


def subtitle(p,x,y,value): label(p,x,y,value,14,MUTED,700,spacing="1.05")


def data_uri(array):
    from PIL import Image
    stream=io.BytesIO()
    Image.fromarray(array).save(stream,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(stream.getvalue()).decode()


def write_svg(p, dest, bounds=None):
    import copy
    node=copy.deepcopy(p)
    if bounds:
        x,y,w,h=bounds
        node.set("viewBox",f"{x} {y} {w} {h}")
        node.set("width",str(w)); node.set("height",str(h))
    ET.ElementTree(node).write(dest,encoding="utf-8",xml_declaration=True)


def render_files(svg, width=W, height=H):
    import gi
    gi.require_version("Rsvg","2.0")
    from gi.repository import Rsvg
    import cairo
    loader=Rsvg.Handle.new_from_file(str(svg))
    v=Rsvg.Rectangle(); v.x=0; v.y=0; v.width=width; v.height=height
    for kind in ("pdf","png"):
        if kind=="pdf":
            scale=.72
            surface=cairo.PDFSurface(str(svg.with_suffix(".pdf")),width*scale,height*scale)
        else:
            scale=1.7
            surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,round(width*scale),round(height*scale))
        cr=cairo.Context(surface); cr.scale(scale,scale); loader.render_document(cr,v)
        if kind=="png": surface.write_to_png(str(svg.with_suffix(".png")))
        surface.finish()


def make(root, output):
    import numpy as np
    output.mkdir(parents=True,exist_ok=True)
    p=ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","xmlns:xlink":"http://www.w3.org/1999/xlink",
                       "viewBox":f"0 0 {W} {H}","width":str(W),"height":str(H),"role":"img"})
    tag(p,"title").text="Geometric action tokenization in a closed control loop"
    tag(p,"desc").text="Actual synchronized images, causal attention, a schematic full-dimensional turn, and a real variable-duration action timeline. The four stages show how an enriched state leads to a new plan."
    defs=tag(p,"defs")
    for name,color in (("teal",TEAL),("ink",INK)):
        m=tag(defs,"marker",id="end-"+name,viewBox="0 0 8 8",refX=7,refY=4,markerWidth=6,markerHeight=6,orient="auto")
        tag(m,"path",d="M0,0 L8,4 L0,8 Z",fill=color)
    rect(p,0,0,W,H,CREAM)
    label(p,36,45,"Geometric action tokenization",36,weight=800)
    label(p,37,77,"A task-conditioned trajectory determines how much of an ordered action plan the robot executes.",21,MUTED)
    starts,ends=[36,366,720,1147],[329,681,1107,1500]
    headers=["Observe the robot","Mix through time","Measure a bend","Execute the plan"]
    for i,(x,end,title) in enumerate(zip(starts,ends,headers)):
        line(p,x,112,end,112,TEAL if i<3 else RUST,3)
        label(p,x,146,"ABCD"[i],18,TEAL if i<3 else RUST,800)
        label(p,x+32,147,title,27,weight=800)
        if i<3:
            arrow(p,end+5,240,starts[i+1]-7,240)
    with np.load(root/SOURCE) as tape:
        ix=int(np.flatnonzero(tape["frames"]==48)[0])
        for x,key,title in [(36,"front","Exterior"),(183,"wrist","Wrist")]:
            frame = tape[key][ix]
            hero = root / "project/media" / f"hero-{key}.webp"
            if hero.is_file():
                from PIL import Image
                with Image.open(hero) as image:
                    pixels = np.asarray(image.convert("RGB"))
                expected = str(tape["signatures"][48, 0 if key == "front" else 1])
                if hashlib.sha256(pixels.tobytes()).hexdigest() == expected:
                    frame = pixels
            tag(p,"image",x=x,y=181,width=137,height=137,**{"{http://www.w3.org/1999/xlink}href":data_uri(frame)})
            rect(p,x,181,137,137,"none",EDGE)
            label(p,x,341,title,18,weight=700)
        cuts=tape["start"].astype(int).tolist(); n=int(tape["steps"])
    subtitle(p,36,386,"INSTRUCTION");label(p,36,414,"“Pick up the butter and",19,weight=700)
    label(p,36,439,"place it in the basket.”",19,weight=700)
    label(p,36,478,"Measured hand pose, motion",17,MUTED)
    label(p,36,501,"and finger aperture",17,MUTED)
    subtitle(p,366,183,"VISUAL TOKENS"); label(p,366,206,"Encode patches from both cameras.",17)
    # A frame token pools patches at that time. The latest causal query can read the entire window.
    xs=[386,444,502,560,618]
    colors=["#c5dbcf","#afcfc2","#92bfae","#70aa96",TEAL]
    for i,(x,c) in enumerate(zip(xs,colors)):
        for row in range(2):
            for col in range(4):
                rect(p,x-15+8*col,227+9*row,7,8,c if (row+col+i)%3 else "#d4e5d9")
        line(p,x,250,x,264,"#829b8e",1.5)
        dot(p,x,270,4.5,c)
        path(p,f"M{x} 277 Q{x} 316 616 328","#8ab2a1" if i<4 else TEAL,1.6 if i<4 else 2.3)
    dot(p,617,328,6,TEAL)
    label(p,368,328,"earlier",14,MUTED)
    label(p,635,330,"now",14,MUTED)
    label(p,366,367,"Causal temporal attention",21,weight=700)
    label(p,366,394,"Goal and robot state condition",17,MUTED)
    label(p,366,417,"the visual readout at each step.",17,MUTED)
    rect(p,366,448,307,52,PALE,radius=5)
    label(p,378,469,"Enriched state  hₜ",18,TEAL,700)
    label(p,378,490,"64-D miniature   /   96-D prototype",15,INK)
    subtitle(p,720,183,"PLAN-CONDITIONED LATENT PATH")
    # This is a conceptual local patch, independent of trajectories used to train or evaluate.
    def surface(u,v):
        x=745+u*239+v*76
        y=308-14*u-43*v-35*u*u+11*np.sin(np.pi*(1.45*u+v/3))
        return (x,y)
    for i in range(9):
        for j in range(4):
            uv=[(i/9,j/4),((i+1)/9,j/4),((i+1)/9,(j+1)/4),(i/9,(j+1)/4)]
            pts=" ".join(f"{x:.1f},{y:.1f}" for x,y in [surface(u,v) for u,v in uv])
            tag(p,"polygon",points=pts,fill="#e1eee4" if (j+i)%3 else "#e8f0e8",stroke="#b4cdbd",stroke_width=.8)
    path(p,"M752 300 C783 299 821 300 855 293 S903 285 925 279",TEAL,5.5)
    path(p,"M925 279 C936 273 945 247 960 235 S1005 215 1040 207",RUST,5.5)
    for x,y in [(752,300),(785,299),(821,298),(855,293),(890,286),(960,235),(993,220),(1040,207)]:
        dot(p,x,y,3.1,CREAM)
    dot(p,925,279,7.5,CREAM,RUST,3)
    path(p,"M927 289 L940 312 L994 312",RUST,1.3)
    label(p,999,317,"cut",14,RUST,700)
    label(p,720,349,"Illustrative projection",14,MUTED)
    label(p,720,387,"uₜ = normalize(zₜ − zₜ₋₁)",21,weight=700)
    label(p,720,418,"Δuₜ = uₜ − uₜ₋₁",21,weight=700)
    label(p,720,456,"z combines the mixed state with the",17,MUTED)
    label(p,720,478,"pending plan. The clock reads Δu",17,MUTED)
    label(p,720,500,"across all latent coordinates.",17,MUTED)
    subtitle(p,1147,183,"GEOMETRIC CLOCK")
    label(p,1147,211,"Signed turn + plan age",21,weight=700)
    label(p,1147,236,"A threshold selects one branch.",17,MUTED)
    path(p,"M1155 257 V358",INK,1.6)
    for y,c,a,b in [(272,TEAL,"Continue","Apply next buffered command."),(351,RUST,"Replan","Predict a fresh ordered sequence.")]:
        dot(p,1155,y,5.5,c); line(p,1161,y,1177,y,c,1.6)
        label(p,1186,y+5,a,20,c,800);label(p,1186,y+31,b,17)
    for i in range(10):
        x=1186+i*28
        rect(p,x,397,24,19,"#cb836b" if i==0 else "#e7cfc0",radius=2)
    label(p,1186,439,"1",14,MUTED);label(p,1438,439,"10",14,MUTED)
    label(p,1147,478,"The expert reads hₜ with the current",17,MUTED)
    label(p,1147,500,"visual and instruction tokens.",17,MUTED)
    # Loop wording distinguishes an action update from end-of-episode reward training.
    path(p,"M1470 523 V546 H70 V525",TEAL,1.8,marker_end="url(#end-teal)")
    rect(p,520,530,504,32,CREAM)
    label(p,772,552,"Apply arm + gripper control, then observe again",17,TEAL,700,"middle")
    line(p,36,582,1500,582,EDGE)
    subtitle(p,36,615,"RECORDED EXECUTION")
    label(p,36,643,"Butter → basket",22,weight=800)
    label(p,36,668,f"{n} controls · {len(cuts)} plans",17,MUTED)
    x0,x1=365,1500
    width=(x1-x0)/n
    for i,(a,b) in enumerate(zip(cuts,cuts[1:]+[n])):
        x=x0+width*a; length=width*(b-a)
        rect(p,x,620,length-1.6,34,TEAL if i%2==0 else "#a8ccbb",radius=1)
        label(p,x+length/2,643,str(b-a),16,"#fff" if i%2==0 else INK,700,"middle")
    for t in (0,25,50,75,100,125,149):
        x=x0+width*t
        line(p,x,657,x,662,MUTED)
        label(p,x,679,str(t),14,MUTED,anchor="end" if t==149 else "middle")
    label(p,365,706,"One block per issued plan. Numbers give the actions actually executed before the next query or episode end.",16,MUTED)
    line(p,36,729,1500,729,EDGE)
    label(p,36,756,"Training",17,TEAL,800)
    label(p,129,756,"Action supervision shapes the mixed state. A separate frozen-motor experiment credits cuts using paired terminal outcomes.",16)
    label(p,36,783,"Encoders",17,TEAL,800)
    label(p,129,783,"The DINO-derived INERTIA prototype and the SigLIP OpenPI miniature are separate implementations. Camera frames and timing above come from the latter.",15,MUTED)
    # XML ElementTree manages xlink automatically for the two embedded images.
    del p.attrib["xmlns:xlink"]
    ET.register_namespace("xlink","http://www.w3.org/1999/xlink")
    dest=output/"architecture.svg";write_svg(p,dest)
    for i,(x,e) in enumerate(zip(starts,ends)):
        write_svg(p,output/f"architecture-panel-{'abcd'[i]}.svg",(x-8,102,e-x+16,416))
    subprocess.run(["/usr/bin/python3",__file__,"--render",str(dest)],check=True)
    (output/"architecture-source.json").write_text(json.dumps({
        "recording":str(SOURCE),"camera_control":48,"camera_width":int(frame.shape[1]),"channels":["front","wrist"],
        "projection":"Illustration of a local latent path and its tangents. Surface is schematic.",
        "execution_controls":n,"launches":cuts,"architecture":"sim/fair_openpi/mini.py",
        "task":"pick up the butter and place it in the basket","training_seed":11},indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=FIG);parser.add_argument("--output",type=Path)
    parser.add_argument("--render",type=Path)
    args=parser.parse_args()
    if args.render: render_files(args.render)
    else: make(args.root,args.output or args.root/"project/figures")
