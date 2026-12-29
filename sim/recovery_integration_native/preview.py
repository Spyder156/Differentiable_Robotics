"""Build static native camera comparisons from the exact enrolled success and failure examples."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    name="DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(name,size)


def capture(presentation):
    root=presentation.parent.parent
    data=json.loads((presentation/"scores.json").read_text())
    out=presentation/"previews";out.mkdir(exist_ok=True)
    records=[]
    for example in data["examples"]:
        label=example["label"]
        if label not in ("option_rescues","option_harms"):continue
        row=next(r for r in data["rows"] if r["id"]==example["id"])
        rid=row["id"];fork=row["outcomes"]["early_active"]["fork"]
        title="A correction rescues the task" if label=="option_rescues" else "A correction interrupts a successful task"
        canvas=Image.new("RGB",(1168,724),"#f7f7f1");draw=ImageDraw.Draw(canvas)
        draw.text((26,17),title,font=font(30,True),fill="#142f33")
        draw.text((26,61),row["instruction"],font=font(20),fill="#243f45")
        draw.text((26,92),f"Official layout {row['layout']}   /   {row['mode'].replace('_',' ')}   /   learned action starts at control {fork}",
                  font=font(16),fill="#446168")
        origins=("Before the decision","16 controls later","64 controls later","Terminal")
        for j,title in enumerate(origins):draw.text((203+239*j,132),title,font=font(17,True),fill="#243f45")
        observed=[]
        for i,key in enumerate(("carry","early_active")):
            archive=root/"test/sealed"/(rid+"_carry.npz") if key=="carry" else root/"intent/test/early_active"/(rid+".npz")
            name="Queued ACT" if key=="carry" else "Learned intention"
            top=164+i*264
            with np.load(archive) as trial:
                clock=trial["frames"];imgs=trial["rgb"];wrist=trial["wrist"];target=int(trial["truth_target"])
                measured=trial["truth_rise"][:,target];grasp=trial["truth_grasp"][:,target]
                touch=trial["truth_touch"][:,target].any(-1);goal=bool(trial["success"]);terminal=int(trial["steps"])
                draw.text((26,top+11),name,font=font(18,True),fill="#243f45")
                draw.text((26,top+42),"Goal reached" if goal else "Goal missed",font=font(17,True),fill="#137044" if goal else "#a63c2c")
                ticks=[]
                for j,t in enumerate((max(0,fork-8),fork+16,fork+64,terminal)):
                    k=max(0,int(np.searchsorted(clock,min(t,terminal),side="right"))-1);tick=int(clock[k]);ticks.append(tick)
                    x=203+239*j
                    canvas.paste(Image.fromarray(imgs[k]).resize((192,192)),(x,top))
                    draw.rectangle((x+128,top+128,x+190,top+190),fill="#e9eee4")
                    canvas.paste(Image.fromarray(wrist[k]).resize((59,59)),(x+130,top+130))
                    condition="bilateral grasp" if grasp[tick] else "finger contact" if touch[tick] else "no contact"
                    draw.text((x,top+197),f"Tick {tick}   ·   {condition}",font=font(14),fill="#243f45")
                    draw.text((x,top+218),f"Target height change {1000*measured[tick]:+.0f} mm",font=font(14),fill="#446168")
                observed.append(dict(policy=key,success=goal,frames=ticks))
        draw.text((26,690),"Actual exterior and wrist cameras. Each terminal column uses that run’s own final tick.",
                  font=font(15),fill="#446168")
        canvas.save(out/(label+".png"))
        records.append(dict(example=label,id=rid,condition=row["mode"],instruction=row["instruction"],fork=fork,native_frames=observed))
    (out/"cases.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("presentation",type=Path)
    capture(parser.parse_args().presentation)
