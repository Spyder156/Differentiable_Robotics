"""Select real paired examples by a published rule and preserve native chronology."""
import argparse
import json
from pathlib import Path
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(n,bold=False):
    name="DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+name,n)


def render(root, tags, name, path):
    tapes=[]
    for tag in tags:
        with np.load(root/"trials"/tag/(name+".npz")) as f:
            tapes.append({k:f[k] for k in ("rgb","wrist_rgb","frames","a","q","launch","task_name","success","steps","terminals","grasp","rise")})
    width=1220;output=Image.new("RGB",(width,585),"#fbf9f2");draw=ImageDraw.Draw(output)
    title=str(tapes[0]["task_name"]).replace("_"," ")
    for i,line in enumerate(textwrap.wrap(title,78)):
        draw.text((26,12+28*i),line,font=font(23,True),fill="#252e30")
    draw.text((28,79),f"{name}   ·   Common physical start, native 20 Hz, exterior and wrist in each cell",
              font=font(15),fill="#4c5f64")
    last=max(int(x["steps"]) for x in tapes)
    requested=np.rint(np.linspace(0,last,4)).astype(int)
    for j,(tag,tape) in enumerate(zip(tags,tapes)):
        y=114+j*204
        draw.text((27,y),tag.replace("_"," ")+"   ·   "+("full goal achieved" if bool(tape["success"]) else "goal incomplete"),
                  font=font(19,True),fill="#166252" if bool(tape["success"]) else "#774e3c")
        tmax=int(tape["steps"])
        g=tape["grasp"][:,tape["terminals"].astype(int)]&(tape["rise"][:,tape["terminals"].astype(int)]>.025)
        for i,t in enumerate(requested):
            actual=min(t,tmax);k=np.searchsorted(tape["frames"],actual,side="right")-1
            shot=int(tape["frames"][k]);origin=(28+295*i,y+31)
            photo=Image.fromarray(np.concatenate((tape["rgb"][k],tape["wrist_rgb"][k]),axis=1))
            output.paste(photo.resize((256,128),Image.Resampling.BILINEAR),origin)
            label=f"tick {shot} · {int((tape['launch']<=shot).sum())} queries"
            if shot==tmax:label+=" · end"
            if g[shot].any():label+=" · lifted"
            draw.text((origin[0],origin[1]+132),label,font=font(13),fill="#363f43")
    draw.text((28,547),"Columns use the same requested native times in both rows. A completed trial holds its actual final frame.",
              font=font(14),fill="#475656")
    output.save(path)


def main(root):
    records=json.loads((root/"native_results.json").read_text())["rows"]
    lookup={(r["tag"],r["id"]):r for r in records if r["init"]==12}
    out=root/"stories";out.mkdir(exist_ok=True);selection={}
    for a,b in (("turn_11","direct_11"),("mature_turn_11","mature_direct_11"),
                ("strong_turn_11","strong_fixed_11"),("reward_fixed_turn_11","reward_fixed_direct_11")):
        ids=sorted({key for mode,key in lookup if mode==a}&{key for mode,key in lookup if mode==b})
        if len(ids)!=40:continue
        note=dict(paired=len(ids))
        for outcome in ("gain","loss"):
            val=int(outcome=="gain")
            eligible=[k for k in ids if lookup[a,k]["success"]==val and lookup[b,k]["success"]==1-val]
            note[outcome]=dict(count=len(eligible),candidates=eligible,shown=eligible[0] if eligible else None)
            if eligible:
                render(root,(a,b),eligible[0],out/(a+"_vs_"+b+"_"+outcome+".png"))
        selection[a+"_vs_"+b]=note
    data=dict(rule="Both policies must have completed all 40 first-layout tasks. For each ordered contrast select the lexicographically first discordant case in each direction. All discordances are listed. Requested sample times are shared, evenly spaced from initial control to the later endpoint, aligned to nearest preceding archived photo. This selection illustrates outcomes; aggregate effects use every pair.",contrasts=selection)
    (out/"index.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
