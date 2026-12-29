"""Train fair direct and signed-turn utility gates using only calibration terminal rewards."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from native import Camera, read_actor


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def save(p,data):
    t=p.with_suffix(".part");t.write_text(json.dumps(data,indent=2,allow_nan=False));t.replace(p)


def encode(root, parent):
    cam=Camera(parent/"inputs",parent/"original_camera.pt")
    with np.load(root/"sensors.npz") as f:
        rgb=f["rgb"]
        assert rgb.shape[:2]==(240,20)
        refs={};images=[];ordering=[]
        for clip in rgb:
            c=[]
            for img in clip:
                key=hashlib.sha256(img.tobytes()).digest()
                if key not in refs:
                    refs[key]=len(images);images.append(img)
                c.append(refs[key])
            ordering.append(c)
        outputs=[]
        for i in range(0,len(images),8):
            outputs.append(cam.encode(images[i:i+8]))
        z=np.concatenate(outputs)[np.asarray(ordering)]
        lang=cam.language[[cam.ids[cam.clean(s)] for s in f["instruction"]]]
        data=[torch.as_tensor(v,device="cuda") for v in (z.astype("f"),f["q"].astype("f"),f["prev"].astype("f"),f["ticks"].astype("int64"))]+[lang]
    save(root/"camera_receipt.json",dict(checkpoint=sha(parent/"original_camera.pt"),frames=4800,unique_images=len(images),
                                      sensor_file=sha(root/"sensors.npz"),embedding=hashlib.sha256(z.tobytes()).hexdigest()))
    del cam;torch.cuda.empty_cache()
    return data


def readout(actor, data, ids, kind):
    z,q,u,t,language=[x[ids] for x in data]
    # All three timepoints receive twelve actual observations from their own past.
    offsets=(0,4,8)
    def join(stream):return torch.cat([stream[:,s:s+12] for s in offsets])
    states=actor.mix(join(z),join(q),join(u),join(t),language.repeat(3,1))[:,-1].chunk(3)
    if kind=="direct":return F.normalize(states[-1],dim=-1)
    a,b,c=states
    return F.normalize(F.normalize(c-b,dim=-1)-F.normalize(b-a,dim=-1),dim=-1)


def run(root,parent):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(.18)
    certified=json.loads((root/"inputs.json").read_text())
    for name in ("sensors.npz","calibration.json","rows.json"):assert sha(root/name)==certified[name]
    assert not (root/"goals.json").exists()
    rows=json.loads((root/"rows.json").read_text());cal=json.loads((root/"calibration.json").read_text())
    assert all(r["id"] in cal for r in rows[:60]) and all(r["id"] not in cal for r in rows[60:])
    y=torch.tensor([cal[r["id"]]["decision"]-cal[r["id"]]["carry"] for r in rows[:60]],device="cuda").float()
    data=encode(root,parent)
    out=root/"fits";out.mkdir(exist_ok=True)
    for seed in (11,22,33):
        schedule=np.random.default_rng(1009+seed).integers(0,60,(240,24))
        weight=parent/"models"/f"bidi_{seed}.pt"
        lock=json.loads((parent/"parents"/f"bidi_{seed}.json").read_text())
        digest=sha(weight)
        assert digest in json.dumps(lock) or sha(weight)==json.loads((parent/"protocol.json").read_text())["weights"][f"bidi_{seed}"]
        sched=hashlib.sha256(schedule.tobytes()).hexdigest()
        for kind in ("turn","direct"):
            for adapted in (False,True):
                name=f"{kind}_{'adapted' if adapted else 'frozen'}_{seed}"
                dest=out/(name+".json")
                if dest.exists():continue
                actor=read_actor(weight).eval()
                head=nn.Linear(192,1).cuda()
                nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
                params=[dict(params=head.parameters(),lr=.001)]
                if adapted:params.append(dict(params=actor.parameters(),lr=.00001))
                opt=torch.optim.AdamW(params,weight_decay=.001)
                def calculate(indices):
                    return readout(actor,data,indices,kind)
                feature=None
                with torch.no_grad():
                    initial=torch.cat([calculate(torch.arange(i,min(i+24,240),device="cuda")) for i in range(0,240,24)])
                    if not adapted:feature=initial.detach()
                losses=[]
                for step,idx in enumerate(schedule):
                    ids=torch.as_tensor(idx,device="cuda")
                    v=calculate(ids) if adapted else feature[ids]
                    pred=head(v).squeeze(1);loss=F.mse_loss(pred,y[ids])
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if step in (0,59,119,239):losses.append(float(loss.detach()))
                with torch.no_grad():
                    vec=feature if feature is not None else torch.cat([calculate(torch.arange(i,min(i+24,240),device="cuda")) for i in range(0,240,24)])
                    pred=head(vec).squeeze(1).cpu().numpy()
                    assert np.all(np.isfinite(pred))
                    movement=(1-(vec*initial).sum(1)).cpu().numpy()
                # Preserve updated mixer and trained head. The source action decoder is unchanged.
                ck=out/(name+".pt");tmp=ck.with_suffix(".part")
                state={k:v.cpu() for k,v in actor.state_dict().items() if adapted and (k=="pos" or k.startswith(("visual.","context.")))}
                torch.save(dict(mixer=state,head={k:v.cpu() for k,v in head.state_dict().items()}),tmp);tmp.replace(ck)
                save(dest,dict(name=name,parent=digest,schedule=sched,protocol=sha(root/"protocol.json"),checkpoint=sha(ck),
                               ids=[r["id"] for r in rows],prediction=pred.tolist(),median=float(np.median(pred[:60])),
                               fit_loss=losses,mean_calibration_cosine_change=float(movement[:60].mean()),mean_test_cosine_change=float(movement[60:].mean())))
                print(name,"complete",flush=True)
                del actor,head,opt,initial,feature,vec,params
                torch.cuda.empty_cache()
    assert len(list(out.glob("*.json")))==12
    (root/"fit.complete").write_text("Twelve reward fits complete.\n")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))

