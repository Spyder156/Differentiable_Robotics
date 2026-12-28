"""Verify actual online and cached camera arithmetic on canonical, physically recorded RGB."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from streams import FrameReader,wait,write,roster

@torch.inference_mode()
def run(root):
    reader=FrameReader(root);r=roster(root);selected=r[::max(1,len(r)//32)];images=[];cached=[]
    for row in selected:
        with np.load(root/row["folder"]/"scenes"/(row["key"]+".npz")) as raw,np.load(root/"forks"/(row["key"]+".npz")) as d:
            images.extend([raw["history"][-1],raw["rgb"][1,-1]]);cached.extend([d["history"][0,-1],d["endpoints"][0,1,-1]])
    rgb=np.stack(images);ref=np.array(cached).astype("float32");origin=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    z={}
    for tag,mat,conv,batch in [("strict_16",False,False,16),("strict_singleton",False,False,1),("native_default_singleton",*origin,1),("native_default_history5",*origin,5)]:
        torch.backends.cuda.matmul.allow_tf32=mat;torch.backends.cudnn.allow_tf32=conv
        x=reader(rgb,batch).astype("float32");z[tag]=x
    stats={}
    for k,a in z.items():
        d=a-ref;flat=a.reshape(len(a),-1);f=ref.reshape(len(a),-1);cos=(flat*f).sum(1)/np.maximum(1e-8,np.linalg.norm(flat,axis=1)*np.linalg.norm(f,axis=1))
        stats[k]=dict(mean_abs=float(np.abs(d).mean()),max_abs=float(np.abs(d).max()),min_cos=float(cos.min()),fraction_identical=float((d==0).mean()),frames=len(a))
    write(root/"results/pixel_parity.json",dict(backend_default=dict(matmul=origin[0],cudnn=origin[1]),reference="Strict float32 extraction on original source fork images, final projection stored fp16. Online/native default literal acquisition captured in this same RunPod image; calibration was performed on strict batches.",rows=[r["key"] for r in selected],metrics=stats))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
