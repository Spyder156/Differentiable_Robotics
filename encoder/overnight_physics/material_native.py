"""Separate fresh matched camera-goal servo for the actual final transformer-block continuations."""
import argparse,json,os,time,copy
from pathlib import Path
import numpy as np
import torch
import native
from streams import FrameReader,wait,write,digest,roster
from material_model import VisualTail,penultimate
from servo_head import ridge,predict,choices,projection,feature
from data import robot


def paths(root):
    tmp=root/"material_servo";base=root/"results/material/native";base.mkdir(exist_ok=True,parents=True);(tmp/"results").mkdir(exist_ok=True,parents=True)
    for p,target in ((tmp/"code",root/"code"),(tmp/"source",root/"source"),(tmp/"core",root/"core"),(tmp/"results/servo",base),(tmp/"sim.ready",root/"sim.ready")):
        if not p.exists():p.symlink_to(target)
    return tmp,base


def register(root):
    tmp,base=paths(root);plan=json.loads((root/"results/servo/protocol.json").read_text());old=plan["cases"]
    cases=[]
    for row in [r for r in old if r["init"]==16]:
        r=copy.deepcopy(row);r["key"]=r["key"].replace("_i16","_i22");r["init"]=22;r["goals"]=r["goals"][:2];cases.append(r)
    plan.update(cases=cases,test_arms=["original_tail","fixed_address","selected_transport","hold","replay"],
                budget="Four view-based decisions across 24 native 20Hz controls, same seven available motor commands, schedule unchanged. 24 instructions, one newly allocated native start 22 each, two prescribed goals including grasp per instruction. Source-selected seed11 calibrated camera family, compare actual final-block continuations. Historical compact servo starts 16,41 are separate.")
    out=base/"protocol.json"
    if out.exists():assert json.loads(out.read_text())==plan
    else:write(out,plan)


def trunks(root):
    base=root/"results/material/native";row=roster(root);reader=FrameReader(root);out=Path("/tmp/material_servo_trunks");out.mkdir(exist_ok=True)
    for r in row:
        p=out/(r["key"]+".npy")
        if p.exists():continue
        with np.load(root/r["folder"]/"scenes"/(r["key"]+".npz")) as f:
            ix=[0,1] if f["rgb"].shape[1]==2 else [3,7];frames=np.concatenate([f["history"][3:4],f["rgb"][:,ix].reshape(-1,224,224,3)])
            x=penultimate(reader,frames);np.save(p,x.cpu().numpy())
    write(base/"trunk.json",dict(rows=[r["key"] for r in row],code=digest(Path(__file__)),model=digest(root/"core/encoder_v1c_step6000.pt")))


class PixelReader:
    def __init__(self,tmp):self.raw=FrameReader(tmp.parent)
    def __call__(self,rgb):return penultimate(self.raw,rgb if rgb.ndim==4 else rgb[None])


class PixelController:
    def __init__(self,tmp,method,seed,reader):
        base=tmp/"results/servo";spec=json.loads((base/f"source_lock_{seed}.json").read_text())
        name=spec["names"][method];self.view=VisualTail(copy.deepcopy(reader.raw)).eval()
        self.reader=reader;self.view.load_state_dict(torch.load(tmp.parent/"results/material/models"/(name+"_11.pt"),weights_only=True,map_location="cuda")["vision"])
        self.p=torch.load(base/"heads"/(method+".pt"),weights_only=True,map_location="cuda");self.R=self.p["R"]
    @torch.inference_mode()
    def begin(self,history,actions,goal):
        c=self.view.cells(self.reader(np.stack([history[-1],goal]))).half().float();self.current=c[0];self.goal=c[1]
    @torch.inference_mode()
    def select(self,dt):
        reg=self.p[str(dt)];est=predict(feature(self.current,self.current,self.goal,self.R),reg["head"])
        return int(choices(est,reg["effects"])),est.cpu().numpy()
    @torch.inference_mode()
    def observe(self,frame,cmd,dt):self.current=self.view.cells(self.reader(frame))[0].half().float()


@torch.inference_mode()
def fit(root):
    tmp,base=paths(root);wait(base/"trunk.json");models=root/"results/material/models"
    for m in ("frozen","fixed_address","image_transport","measured_transport"):wait(models/(m+"_11.json"))
    criteria={n:min(e["metrics"]["source_criterion"] for e in json.loads((models/(n+"_11.json")).read_text())["history"]) for n in ["image_transport","measured_transport"]}
    names=dict(original_tail="frozen",fixed_address="fixed_address",selected_transport=min(criteria,key=criteria.get))
    read=FrameReader(root);tail=VisualTail(read);R=projection();rows=roster(root);fitdata={}
    for alias,method in names.items():
        ck=torch.load(models/(method+"_11.pt"),map_location="cuda",weights_only=True);tail.load_state_dict(ck["vision"]);xx=[];qq=[]
        for r in rows:
            f=np.load(Path("/tmp/material_servo_trunks")/(r["key"]+".npy"));cells=tail.cells(torch.from_numpy(f).cuda()).half().float()
            c=cells[:1,None].expand(7,2,-1,-1);goal=cells[1:].reshape(7,2,17,32);xx.append(feature(c,c,goal,R))
            with np.load(root/"forks"/(r["key"]+".npz")) as d:
                q=torch.tensor(d["q"],device="cuda").float();ii=[0,1] if q.shape[1]==2 else [3,7]
                qq.append((robot(q[:,ii])-robot(torch.tensor(d["history_q"][-1],device="cuda")))*1000)
        x=torch.stack(xx);y=torch.stack(qq);selection={};heads={"R":R.cpu()}
        part=np.array([r["part"] for r in rows]);tr=part=="train";v=part=="validation"
        assert tr.sum()==192 and v.sum()==60
        for i,h in enumerate((4,8)):
            effects=y[tr,:,i].mean(0);candidates=[]
            for lam in (.0003,.003,.03,.3):
                model=ridge(x[tr,:,i],y[tr,:,i],lam);est=predict(x[v,:,i],model);a=choices(est,effects);truth=y[v,:,i]
                got=truth[torch.arange(len(truth),device="cuda")[:,None],a]
                metric=truth.new_tensor([1,1,1,.5]);score=(metric*(got-truth)).norm(dim=-1).mean()+.1*(metric*(est-truth)).norm(dim=-1).mean()
                candidates.append((float(score),lam,model))
            best=min(range(len(candidates)),key=lambda j:candidates[j][0]);heads[str(h)]={"head":{k:v.cpu() for k,v in candidates[best][2].items()},"effects":effects.cpu()}
            selection[str(h)]=[v[:2] for v in candidates]
        folder=base/"heads";folder.mkdir(exist_ok=True);p=folder/(alias+".pt");torch.save(heads,p)
        fitdata[alias]=dict(camera=digest(models/(method+"_11.pt")),head=digest(p),source=selection)
    write(base/"source_lock_11.json",dict(names=names,family=criteria,files=fitdata,protocol=digest(base/"protocol.json"),native_task_roster_before_outcomes=True))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["register","trunk","fit","capture","deploy"]);p.add_argument("--part",type=int,default=0);p.add_argument("--total",type=int,default=2);a=p.parse_args();torch.set_num_threads(1)
    if a.mode=="register":register(a.root)
    elif a.mode=="fit":fit(a.root)
    elif a.mode=="trunk":trunks(a.root)
    else:
        tmp,base=paths(a.root);native.FrameReader=PixelReader;native.Controller=PixelController
        a.root=tmp;a.port=(22650 if a.mode=="capture" else 22660)+a.part;a.seed=11;a.only=""
        native.main(a)
