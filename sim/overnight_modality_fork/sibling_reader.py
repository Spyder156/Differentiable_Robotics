"""Show every same-command sibling pair whose preferred recovery action reverses."""
import base64
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def read(p):return json.loads(p.read_text())


def media(im):
    h,w=im.shape[1:3]
    sheet=Image.new("RGB",(5*w,4*h))
    for i,frame in enumerate(im):sheet.paste(Image.fromarray(frame),((i%5)*w,(i//5)*h))
    mem=io.BytesIO();sheet.save(mem,"WEBP",quality=78,method=3)
    return "data:image/webp;base64,"+base64.b64encode(mem.getvalue()).decode()


def run(root):
    b=root/"encoder_ablation";m=b/"modality_fork";d=read(m/"predictions.json")
    assert (m/"verified.json").is_file()
    ids=d["ids"];goals=read(b/"recovery_credit/goals.json")|read(b/"recovery_replication/native_goals.json")
    u={name:{view:np.mean(per_seed,axis=0) for view,per_seed in views.items()} for name,views in d["models"].items()}
    records={};pairs=[];coverage={}
    for cohort,indices in (("original",range(180)),("fresh",range(180,270))):
        all_pairs=opposite=hits=0
        for i in indices:
            j=d["nominal_index"][i]
            if i==j:continue
            all_pairs+=1
            r,c=ids[i],ids[j]
            def gain(k):return goals[k]["decision"]-goals[k]["carry"]
            if gain(r)*gain(c)!=-1:continue
            opposite+=1
            correct=all((u["adapted_turn"]["actual"][z]>0)==(gain(ids[z])>0) for z in (i,j))
            hits+=correct
            source=root/"evidence/recovery" if cohort=="original" else b/"recovery_replication"
            for z in (i,j):
                key=ids[z]
                if key in records:continue
                suffix=key.split("/")[-1];sub="test" if cohort=="original" else ""
                with np.load(source/"prefix"/sub/(suffix+".npz")) as f,np.load(source/"branches"/sub/(suffix+"_carry.npz")) as branch:
                    end=int(f["decision"]);ix=np.where((f["ticks"]>end-20)&(f["ticks"]<=end))[0]
                    assert len(ix)==20;obj=int(branch["truth_target"])
                    records[key]=dict(id=key,task=str(f["instruction"]),mode=str(f["mode"]),target=str(f["target"]),
                        rgb=media(f["rgb"][ix]),wrist=media(f["wrist"][ix]),ticks=f["ticks"][ix].tolist(),q=f["q"][ix].tolist(),
                        commands=f["prev"][ix].tolist(),goal=goals[key],evidence=bool(branch["truth_grasp"][end,obj]),
                        rise_mm=float(1000*(branch["truth_positions"][end,obj,2]-branch["truth_z0"][obj])),
                        outputs={model:{view:float(vec[z]) for view,vec in vs.items()} for model,vs in u.items()})
            assert np.array_equal(records[r]["commands"],records[c]["commands"]) and records[r]["ticks"]==records[c]["ticks"]
            pairs.append(dict(cohort=cohort,nominal=c,perturbed=r,correct=bool(correct)))
        coverage[cohort]=dict(perturbed=all_pairs,opposite=opposite,both_correct=int(hits))
    assert coverage["fresh"]["opposite"]==12 and coverage["original"]["opposite"]==16
    out=root/"reader";data=dict(records=records,pairs=sorted(pairs,key=lambda v:(v["cohort"],v["perturbed"])),coverage=coverage)
    template=Path(__file__).with_name("siblings.html").read_text()
    (out/"same-motion.html").write_text(template.replace("__SIBLINGS__",json.dumps(data,separators=(",",":")).replace("</","<\\/")))
    print(coverage)


if __name__=="__main__":run(Path(sys.argv[1]))

