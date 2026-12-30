"""A matched update control that removes only the binary goal difference from the loss."""
import hashlib
import json
from pathlib import Path
import shutil

import torch

from fit import load,terms
from observer import Observer

SOURCE=Path("/workspace/fair_teacher")
OUT=Path("/workspace/fair_binary")


def main():
    d,groups=load(SOURCE);tr,va=groups["train"],groups["validation"]
    expected=json.loads((SOURCE/"fit.json").read_text())["models"]
    masked=dict(d);masked["reward"]=d["reward"].clone();masked["reward"][:,0]=0
    result={}
    for folder in ("true","masked","zero"):
        loc=OUT/folder;loc.mkdir(exist_ok=True)
        link=loc/"calibration"
        if not link.exists():link.symlink_to(SOURCE/"calibration",target_is_directory=True)
    for clock in ("direct","turn"):
        for name,data in (("true",d),("masked",masked)):
            torch.manual_seed(11)
            m=Observer(d["vision"].shape[-1],d["text"].shape[-1],clock).cuda()
            m.qmean.copy_(d["q"][tr].mean((0,1)));m.qsd.copy_(d["q"][tr].std((0,1)).clamp_min(.02))
            r=torch.Generator(device="cuda").manual_seed(289)
            opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=.02)
            records=[]
            for step in range(601):
                if step:
                    ids=tr[torch.randint(len(tr),(min(len(tr),32),),generator=r,device="cuda")]
                    loss,_,_=terms(m,data,ids);opt.zero_grad(set_to_none=True)
                    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.5);opt.step()
                if step not in (0,100,300,600):continue
                with torch.no_grad():
                    _,aux,scores=terms(m,d,va);chosen=scores.argsort(descending=True)[:len(va)//2]
                    utility=float(d["reward"][va][chosen,:2].sum())
                records.append(dict(step=step,validation_aux=float(aux),advantage_return=utility))
                if name=="true":
                    original=next(x for x in expected[clock]["steps"] if x["step"]==step)
                    records[-1]["validation_aux_deviation"]=abs(float(aux)-original["validation_aux"])
                    records[-1]["return_deviation"]=abs(utility-original["advantage_return"])
                    ck=torch.load(SOURCE/"source_candidates"/f"{clock}_step{step}.pt",weights_only=True,map_location="cpu")
                    records[-1]["max_weight_deviation"]=max((m.state_dict()[k].detach().cpu().double()-v.double()).abs().max().item() for k,v in ck["state"].items())
                    if step in (0,600):
                        target=OUT/("zero" if step==0 else "true")/(clock+".pt")
                        shutil.copyfile(SOURCE/"source_candidates"/f"{clock}_step{step}.pt",target)
                if step==600 and name=="masked":
                    torch.save(dict(state=m.state_dict(),mode=clock,step=step,vision_dim=d["vision"].shape[-1],
                                    text_dim=d["text"].shape[-1]),OUT/name/(clock+".pt"))
            result[name+"/"+clock]=records
    result["sha256"]={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*/*.pt"))}
    (OUT/"fits.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":main()

