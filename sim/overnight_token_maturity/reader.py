"""Illustrate the isolated late-history intervention using native films and actual plans."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image


def read(p):return json.loads(p.read_text())


def film(path,out):
    with np.load(path) as z:
        images=z["rgb"];ticks=z["frames"];n=len(images);h,w=images.shape[1:3]
        sheet=Image.new("RGB",(8*w,((n+7)//8)*h))
        for i,im in enumerate(images):sheet.paste(Image.fromarray(im),((i%8)*w,(i//8)*h))
        name=path.stem+".webp";sheet.save(out/name,quality=78,method=3)
        raw={k:z[k] for k in ("a","launch","memory","proposal","observation_ticks","source_full_plan","normal_current")}
        return (dict(file=name,ticks=ticks.tolist(),width=w,height=h,goal=bool(z["success"]),
                     task=str(z["task_name"]).replace("_"," "),end=int(z["steps"])),raw)


def build(root):
    assert (root/"verified.json").is_file()
    page=root/"reader";media=page/"films";media.mkdir(parents=True,exist_ok=True)
    info=read(root/"outcomes.json")
    audits={(r["suite"],r["task"],r["init"],r["seed"]):r for r in read(root/"pairs.json") if r["contrast"]=="full/mature_prefix"}
    cases=[]
    for r in info:
        key=(r["suite"],r["task"],r["init"],r["seed"]);audit=audits[key];assert audit["common_observations"] and audit["initial"]
        prefix=f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}"
        def load(mode):return film(root/"native"/(prefix+"_"+mode+"_"+str(r["seed"])+".npz"),media)
        a,x=load("full");b,y=load("mature_prefix")
        t=audit["first_changed_command"];launch=20 if t is None else t//10*10
        q=np.flatnonzero(x["launch"]==launch);q=q[0] if len(q) and (y["launch"]==launch).any() else None
        first=None
        if q is not None:
            left,right=x["memory"][q].astype("f"),y["memory"][q].astype("f")
            assert np.array_equal(left[-1],right[-1]) and np.array_equal(x["source_full_plan"][q],y["source_full_plan"][q])
            assert np.array_equal(x["a"][:launch],y["a"][:launch])
            first=dict(launch=int(launch),frames=x["observation_ticks"][q].tolist(),slot_rms=np.sqrt(np.square(left-right).mean(1)).tolist(),
                       now_gap=float(np.max(np.abs(left[-1]-right[-1]))),plans=[z["proposal"][q,:10].astype("f").round(5).tolist() for z in (x,y)])
        cases.append(dict(id=prefix+"_"+str(r["seed"]),cohort=r["cohort"],exposure=r["exposure"],full=a,frozen=b,
                          first_change=t,matching_controls=t if t is not None else min(a["end"],b["end"]),first=first))
    result=read(root/"scores.json");rows=[]
    for cohort in ("original","replication","all"):
        g=result["groups"][cohort+"/all"];rows.append(dict(cohort=cohort,n=g["n"],rates=g["rates"]))
    data=dict(cases=cases,groups=rows,summary=result["groups"]["all/all"]["contrasts"]["full/mature_prefix"]["goal"])
    (page/"data.js").write_text("const INSPECT="+json.dumps(data,separators=(",",":"))+";\n")
    shutil.copy(Path(__file__).with_name("reader.html"),page/"index.html")
    print(len(cases),"paired histories and",len(list(media.glob("*.webp"))),"complete rollout filmstrips")


if __name__=="__main__":build(Path(sys.argv[1]))

