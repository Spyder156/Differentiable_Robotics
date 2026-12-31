"""Encode two verified, synchronized camera tapes with the actual actuator choices."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size):
    f=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(f),size) if f.exists() else ImageFont.load_default()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--labels",nargs=2,required=True)
    args=parser.parse_args()
    pairs=[]
    for p in (args.first,args.second):
        with np.load(p) as z:
            pairs.append(dict(z))
    assert pairs[0]["initial"].tolist()==pairs[1]["initial"].tolist()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    size=(562,682)
    tmp=args.output.with_suffix(".part.mp4")
    encoder=subprocess.Popen(["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                  "-s",f"{size[0]}x{size[1]}","-r","20","-i","-","-an","-c:v","libx264","-preset","fast","-crf","17",
                  "-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE)
    textfont=font(13);titlefont=font(17)
    total=max(len(p["actions"]) for p in pairs)
    try:
        for tick in range(total+21):
            t=min(tick,total)
            img=Image.new("RGB",size,"#12202a");d=ImageDraw.Draw(img)
            d.text((14,9),str(pairs[0]["instruction"]).capitalize(),font=titlefont,fill="white")
            d.text((14,36),f"Control {t} / {total}     •     {t/20:.2f} s     •     Native dual-camera observations",font=textfont,fill="#bed0d9")
            for i,(p,label) in enumerate(zip(pairs,args.labels)):
                n=len(p["actions"]); k=min(t,n); x=14+i*278
                d.text((x,68),label,font=titlefont,fill="white")
                img.paste(Image.fromarray(p["front"][k]),(x,97))
                img.paste(Image.fromarray(p["wrist"][k]),(x,378))
                d.text((x,355),"Exterior camera",font=textfont,fill="#bed0d9")
                finished=t>=n
                status="Wrist camera"
                if finished:status+="  ·  "+("Goal met" if bool(p["success"]) else "Time limit")
                d.text((x,636),status,font=textfont,fill="#b4eadb" if finished and bool(p["success"]) else "#e0d5c5")
                line_y=664
                d.rectangle((x,line_y,x+255,line_y+3),fill="#465966")
                d.rectangle((x,line_y,x+int(255*k/total),line_y+3),fill="#8eafbd")
                for j,window_tick in enumerate(p["ticks"]):
                    active="changed" in p and p["changed"][j]
                    if "windows" in p:active=p["windows"][j]!=5
                    if active and window_tick<=k:
                        u=x+int(255*window_tick/total)
                        d.rectangle((u,line_y-3,u+2,line_y+4),fill="#ffd05f")
                        if window_tick<=k<window_tick+4 and not finished:
                            d.rectangle((x,93,x+255,96),fill="#ffd05f")
            encoder.stdin.write(img.tobytes())
    finally:
        encoder.stdin.close()
        result=encoder.wait()
    if result:raise RuntimeError(f"Video encoder exited {result}")
    tmp.replace(args.output)


if __name__=="__main__":
    main()
