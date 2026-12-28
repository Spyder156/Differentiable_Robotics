"""Package one full-resolution filmed solver replay with quantitative camera and hand geometry."""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def angular(x,clock,dt,h):
    ids=np.arange(h,len(x)-h)
    ids=ids[np.isclose(clock[ids+h]-clock[ids-h],2*h*dt,atol=1e-8,rtol=0)]
    before=x[ids]-x[ids-h];after=x[ids+h]-x[ids]
    nb=np.linalg.norm(before,axis=1);na=np.linalg.norm(after,axis=1);ok=(nb>0)&(na>0)
    val=np.arccos(np.clip((before[ok]*after[ok]).sum(1)/(nb[ok]*na[ok]),-1,1))*180/np.pi
    out=[None]*len(clock)
    for i,v in zip(ids[ok],val):out[int(i)]=round(float(v),3)
    return out


def projected(ref,variants):
    # The temporal Gram matrix avoids materializing a 13,056-square covariance.
    cx=ref.astype("d")-ref.mean(0,dtype="d")
    ev,u=np.linalg.eigh(cx@cx.T);basis=cx.T@(u[:,-3:][:,::-1]/np.sqrt(ev[-3:][::-1]))
    mu=ref.mean(0,dtype="d")
    return {k:np.round((v-mu)@basis,5).tolist() for k,v in variants.items()},float(ev[-3:].sum()/ev.sum())


def generate(root):
    sub=root/"encoder_ablation/substep";spec=json.loads((sub/"protocol.json").read_text());case=spec["cases"][0];name=case["id"]
    with np.load(sub/"capture"/(name+".npz")) as f:
        t=f["seconds"];q=1000*f["xyz"];jaw=1000*np.abs(np.diff(f["finger"],axis=1)[:,0])
        rgb=f["rgb"];dt=float(f["solver_dt"]);ticks=f["native_tick"]
    with np.load(sub/"source"/(name+".npz")) as f:command=f["a"][ticks]
    cells=16;side=rgb.shape[1];sprite=Image.new("RGB",(cells*side,((len(rgb)+cells-1)//cells)*side))
    for i,a in enumerate(rgb):sprite.paste(Image.fromarray(a),(i%cells*side,i//cells*side))
    buf=io.BytesIO();sprite.save(buf,format="WEBP",lossless=True,method=4)
    data=dict(instruction=case["instruction"],id=name,seconds=t.round(5).tolist(),dt=dt,side=side,columns=cells,
        action_ticks=ticks.tolist(),command=command.round(4).tolist(),xyz=q.round(4).tolist(),jaw=jaw.round(4).tolist(),
        hand={h:angular(q,t,dt,h) for h in (1,8,25)},arms={})
    for arm in ("dino","ordered","static"):
        with np.load(sub/"features"/arm/(name+".npz")) as f:v={k:f[k].astype("f") for k in ("fp32","bf16")}
        if arm!="dino":
            with np.load(sub/"precision"/(arm+"_"+name+".npz")) as f:v["fp16"]=f["fp16_compute"].astype("f")
        xyz,ratio=projected(v["fp32"],v)
        data["arms"][arm]=dict(projected=xyz,fraction=ratio,dimension=v["fp32"].shape[1],
            angles={k:{h:angular(x,t,dt,h) for h in (1,8,25)} for k,x in v.items()})
    text=Path(__file__).with_name("solver_view.html").read_text().replace("__STUDY__",json.dumps(data,separators=(",",":"),allow_nan=False).replace("</","<\\/"))
    text=text.replace("__SPRITE__",base64.b64encode(buf.getvalue()).decode("ascii"))
    dest=root/"reader/solver-microscope.html";tmp=dest.with_suffix(".part");tmp.write_text(text);tmp.replace(dest)
    print(name,len(rgb),side,dest.stat().st_size)


if __name__=="__main__":generate(Path(sys.argv[1]))
