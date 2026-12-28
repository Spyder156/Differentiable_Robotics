"""Export representative full spatial predictions on fixed recorded scenes, without selecting by score."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from material_model import VisualTail,Transport
from streams import FrameReader,wait,write,digest

@torch.inference_mode()
def run(root):
    out=root/"results/material";wait(out/"frozen.json");rows=json.loads((out/"protocol.json").read_text())["rows"];reader=FrameReader(root);view=VisualTail(reader);spec={}
    for part in ("train","newtask"):
        row=next(r for r in rows if r["part"]==part);key=row["key"];folder=Path("/tmp/nightcam_panels")/key;f=np.load(folder/"labels.npz");pairs=f["pair"];i=np.where(np.diff(pairs,axis=1).flatten()==8)[0];k=i[len(i)//2];t0,t1=pairs[k]
        ix={int(t):i for i,t in enumerate(f["ticks"])};x=torch.as_tensor(np.array(np.load(folder/"hidden.npy",mmap_mode="r")[ix[t0]:ix[t0]+1]),device="cuda")
        actions=torch.as_tensor(f["action"][t0:t1],device="cuda").float()[None];mask=torch.ones(1,8,device="cuda",dtype=torch.bool)
        v=f["valid_backward"][k];gt=(f["backward"][k]*v[...,None]).sum(2)/np.maximum(1,v.sum(2,keepdims=True));allvals=dict(actual=gt,valid=v.mean(2))
        for name in ("frozen","fixed_address","image_transport","measured_transport"):
            d=torch.load(out/"models"/(name+"_11.pt"),weights_only=True,map_location="cuda");view.load_state_dict(d["vision"])
            head=Transport().cuda().eval();head.load_state_dict(d["transport"]);scene,p=view(x);_,field,_,_=head(scene,p,actions,mask,name)
            allvals[name]=field[0].cpu().numpy() if name!="fixed_address" else np.zeros_like(gt)
        loc=out/(part+"_fields.npz");np.savez_compressed(loc,**allvals);spec[part]=dict(source=key,pair=[int(t0),int(t1)],directions="Target patch back to the source, in native 224-pixel coordinates. Predictions given source RGB and eight proposed commands; target RGB and native field used only in side-by-side figure.",sha=digest(loc))
    write(out/"display.json",spec)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();run(a.root)
