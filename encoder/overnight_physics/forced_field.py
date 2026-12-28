"""Secondary, explicitly named true-surface camera deployment, independent of the chosen camera family."""
import argparse,copy,json
from pathlib import Path
import numpy as np
import torch
import native
from material_native import PixelController,PixelReader
from material_model import VisualTail
from streams import FrameReader,roster,wait,write,digest
from servo_head import projection,feature,ridge,predict,choices
from data import robot

def paths(root):
    main=root/"results/material/native";out=root/"results/material/forced_field";out.mkdir(exist_ok=True);tmp=root/"field_servo";(tmp/"results").mkdir(exist_ok=True,parents=True)
    for p,t in ((tmp/"code",root/"code"),(tmp/"source",root/"source"),(tmp/"core",root/"core"),(tmp/"sim.ready",root/"sim.ready"),(tmp/"results/servo",out),(out/"targets",main/"targets")):
        if not p.is_symlink():p.symlink_to(t)
    return main,out,tmp
def reg(root):
    main,out,tmp=paths(root);p=out/"protocol.json";plan=json.loads((main/"protocol.json").read_text())
    plan.update(test_arms=["supervised_field"],scope="Secondary selection-independent measured-surface pixel arm. Registered following held-out flow measurement but before any of the native init22 continuations were deployed. Same original published endpoints, 24 instructions × 2 physical goals, paired with fixed and source-selected cameras. No native selection or adaptation.")
    if p.exists():assert json.loads(p.read_text())==plan
    else:
        assert not (main/"native_11").exists() or not any((main/"native_11").glob("*.npz"))
        write(p,plan)
@torch.inference_mode()
def fit(root):
    main,out,tmp=paths(root);wait(main/"trunk.json");models=root/"results/material/models";p=models/"measured_transport_11.pt";cam=VisualTail(FrameReader(root)).eval()
    cam.load_state_dict(torch.load(p,map_location="cuda",weights_only=True)["vision"]);R=projection();rows=[r for r in roster(root) if r["part"] in ("train","validation")];x=[];y=[]
    for r in rows:
        h=torch.tensor(np.load(Path("/tmp/material_servo_trunks")/(r["key"]+".npy")),device="cuda");z=cam.cells(h).half().float()
        current=z[0].expand(7,2,-1,-1);x.append(feature(current,current,z[1:].reshape(7,2,17,32),R))
        with np.load(root/"forks"/(r["key"]+".npz")) as d:
            q=torch.tensor(d["q"],device="cuda");assert q.shape[1]==8;y.append((robot(q[:,[3,7]])-robot(torch.tensor(d["history_q"][-1],device="cuda")))*1000)
    x=torch.stack(x);y=torch.stack(y);tr=np.array([r["part"]=="train" for r in rows]);val=~tr
    heads=dict(R=R.cpu());meta={}
    for i,hr in enumerate((4,8)):
        eff=y[tr,:,i].mean(0);c=[]
        for scale in (.0003,.003,.03,.3):
            model=ridge(x[tr,:,i],y[tr,:,i],scale);est=predict(x[val,:,i],model);actual=y[val,:,i];ch=choices(est,eff);got=actual[torch.arange(len(actual),device="cuda")[:,None],ch]
            weight=eff.new_tensor([1,1,1,.5]);score=((got-actual)*weight).norm(dim=-1).mean()+.1*((est-actual)*weight).norm(dim=-1).mean()
            c.append((float(score),scale,model))
        j=min(range(len(c)),key=lambda j:c[j][0]);heads[str(hr)]=dict(head={k:v.cpu() for k,v in c[j][2].items()},effects=eff.cpu());meta[hr]=[j[:2] for j in c]
    folder=out/"heads";folder.mkdir(exist_ok=True);hh=folder/"supervised_field.pt";torch.save(heads,hh)
    write(out/"source_lock_11.json",dict(names={"supervised_field":"measured_transport"},parent=digest(main/"source_lock_11.json"),camera=digest(p),head=digest(hh),source_calibration=meta,protocol=digest(out/"protocol.json")))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["register","fit","deploy"]);p.add_argument("--part",type=int,default=0);p.add_argument("--total",type=int,default=2);a=p.parse_args();torch.set_num_threads(1)
    if a.mode=="register":reg(a.root)
    elif a.mode=="fit":fit(a.root)
    else:
        main,b,tmp=paths(a.root);wait(main/"native_11"/f"shard_{a.part}.json")
        native.FrameReader=PixelReader;native.Controller=PixelController;a.root=tmp;a.seed=11;a.port=22780+a.part;a.only="supervised_field";native.main(a)
