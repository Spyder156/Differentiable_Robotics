"""Apply the trained readers to a true observed prefix with no simulator coordinates or outcome labels."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from features import Camera,clean
from observer import Observer,text_code
from train import savejson,digest
R=Path(os.getenv("ACQUISITION_ROOT","/workspace/evidence"));S=R/"recovery"
MODES=("causal_all","prefix_all","last_all","prefix_state","prefix_vision")
class Reader:
    def __init__(self,all_modes=True):
        self.camera=Camera();self.models={}
        for m in (MODES if all_modes else ("prefix_all",)):
            self.models[m]=[]
            for seed in (11,22,33):
                ck=R/"models"/(m+"_s"+str(seed)+".pt");doc=torch.load(ck,map_location="cpu",weights_only=True);net=Observer(m).cuda().eval();net.load_state_dict(doc["state"])
                self.models[m].append(net)
        with np.load(R/"language/text_clip.npz") as f:self.words={clean(n):np.float32(t[v.astype(bool)].mean(0)) for n,t,v in zip(f["sentences"],f["tokens"],f["mask"])}
    def extract(self,d):
        i=np.flatnonzero(d["ticks"]%2==0);images=np.stack([d["rgb"][i],d["wrist"][i]],1).reshape(-1,*d["rgb"].shape[1:])
        z=np.concatenate([self.camera.encode(images[s:s+48]) for s in range(0,len(images),48)]).reshape(len(i),2,17,96)
        v=self.words[clean(d["instruction"])];v=v/(np.linalg.norm(v)+1e-8)
        return dict(z=z,q=d["q"][i],prev=d["prev"][i],ticks=d["ticks"][i],goal=v,name=text_code(d["target"]))
    @torch.inference_mode()
    def predict(self,x,close,tick):
        ii=np.flatnonzero(x["ticks"]<=tick);end=len(ii)-1;old=max(0,int((x["ticks"][ii]<=close).sum())-1)
        z,q,u=[torch.tensor(x[k][None,ii],device="cuda",dtype=torch.float32) for k in ("z","q","prev")]
        l,n=[torch.tensor(x[k][None],device="cuda",dtype=torch.float32) for k in ("goal","name")]
        e=torch.tensor([end],device="cuda");o=torch.tensor([old],device="cuda");out={}
        for k,models in self.models.items():
            vals=[]
            for net in models:
                with torch.autocast("cuda",torch.bfloat16):now,prior=net(z,q,u,l,n,e,o)
                vals.append(torch.cat([now[0],prior[0,:1]]).float().sigmoid().cpu().numpy())
            out[k]=np.mean(vals,0).tolist()
        return out
def source_features(x,q,stage="decision"):
    d=x[stage];p=d["prefix_all"];s=d["prefix_state"];v=d["prefix_vision"]
    return np.array([1-p[0],1-p[1],1-p[2],1-p[4],p[3],1-s[0],1-v[0],abs(q[-1,6]-q[-1,7]),q[-1,2]-q[0,2]],np.float64)
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");reader=Reader();meta=json.loads((S/"protocol.json").read_text())
    for split in ("cal","test"):
        fs=sorted((S/"prefix"/split).glob("*.npz"));assert len(fs)==meta["n_"+split]
        out={}
        for p in fs:
            with np.load(p) as f:d={k:f[k] for k in ("rgb","wrist","q","prev","ticks","instruction","target","source_close","decision","initial","prefix_hash","group","task_name","heldout")}
            x=reader.extract(d);c=int(d["source_close"]);dt=int(d["decision"])
            stages={k:reader.predict(x,c,t) for k,t in (("early",c+3),("decision",dt),("late",dt+12))}
            out[p.stem]=dict(**stages,utility_input=source_features(stages,d["q"][d["ticks"]<=dt]).tolist(),initial=str(d["initial"]),prefix_hash=json.loads(str(d["prefix_hash"])),
                       group=str(d["group"]),task=str(d["task_name"]),heldout=bool(d["heldout"]))
        savejson(S/(split+"_reader_scores.json"),out)
    print("Sensory prefixes scored",flush=True)
if __name__=="__main__":main()
