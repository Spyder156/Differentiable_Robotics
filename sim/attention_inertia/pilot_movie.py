"""Synchronize verified native recordings and display each LIBERO task predicate."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def movie(root,layout):
    directory=root/"replay";label={"stock":"Released π0.5","frozen":"Frozen INERTIA","joint":"Joint INERTIA"}
    data={}
    for mode in label:
        with np.load(directory/f"10_8_{layout}_{mode}.npz") as z:data[mode]={k:z[k] for k in z.files}
    font="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    body=ImageFont.truetype(font,16);small=ImageFont.truetype(font,13);title=ImageFont.truetype(font,22)
    width=816;height=670
    out=directory/f"moka_{layout}.mp4";tmp=directory/f"moka_{layout}.part.mp4"
    proc=subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r","8","-i","-","-an","-c:v","libx264","-crf","18","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE)
    end=max(int(z["ticks"][-1]) for z in data.values())
    timeline=list(range(0,end+1,4))+[end]*10
    try:
        for step in timeline:
            canvas=Image.new("RGB",(width,height),"#0f1b20");d=ImageDraw.Draw(canvas)
            d.text((10,6),"Put both moka pots on the stove",font=title,fill="white")
            d.text((10,36),f"LIBERO-Long   ·   Layout {layout}   ·   Control {step}   ·   Exterior above, wrist below",font=body,fill="#c6d6d7")
            for i,(mode,z) in enumerate(data.items()):
                x=8+i*270;last=int(z["ticks"][-1]);physical=min(step,last)
                j=int(np.searchsorted(z["ticks"],physical,side="right")-1)
                d.text((x,66),label[mode],font=body,fill="white")
                canvas.paste(Image.fromarray(z["front"][j]),(x,93));canvas.paste(Image.fromarray(z["wrist"][j]),(x,351))
                flags=z["flags"][physical]
                for col,(name,met) in enumerate(zip(("Pot 1","Pot 2","Stove on"),flags)):
                    dx=x+col*79
                    d.ellipse((dx,619,dx+9,628),fill="#75e6a2" if met else "#57656a")
                    d.text((dx+13,614),name,font=small,fill="#d9e4e5")
                status=f"Complete at {last}" if bool(z["success"]) else f"Time limit at {last}"
                d.text((x,643),status if step>=last else "Executing",font=body,fill=("#8aefb0" if bool(z["success"]) else "#ffada2") if step>=last else "white")
            proc.stdin.write(canvas.tobytes())
    finally:proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError("Video encode failed")
    tmp.replace(out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);args=p.parse_args()
    for layout in (17,38):movie(args.root,layout)
