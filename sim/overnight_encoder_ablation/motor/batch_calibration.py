"""Locate the numerical batch path of the source encoder representations before native testing."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from design import atomic,sha
from precision_native import difference
from sensor import RegionalCamera


class PaddedSensor(RegionalCamera):
    def __init__(self,base,kind="v1c",size=64,precision="bf16"):
        super().__init__(base,kind);self.size=size;self.precision=precision

    @torch.inference_mode()
    def encode(self,frames,slot=0,peer="repeat",return_full=False):
        n=len(frames);assert n+slot<=self.size
        images=[np.asarray(Image.fromarray(f).resize((224,224),Image.Resampling.BICUBIC))for f in frames]
        filler=images[-1]if peer=="repeat"else np.zeros_like(images[0])
        images=[filler]*slot+images+[filler]*(self.size-n-slot)
        pixels=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().cuda().float()/255
        oldc=torch.backends.cudnn.allow_tf32;oldm=torch.backends.cuda.matmul.allow_tf32
        try:
            if self.precision=="fp32":torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.precision=="bf16"):
                h=self.net((pixels-self.mean)/self.dev).half().float()[slot:slot+n]
            a,u,b,v=self.p
            out=torch.cat([((h[:,:256]-a)@u)[:,None],(h[:,256:].reshape(n,16,128)-b)@v],1).flatten(1).half().cpu().numpy()
            return (out,h.cpu().numpy()) if return_full else out
        finally:torch.backends.cudnn.allow_tf32=oldc;torch.backends.cuda.matmul.allow_tf32=oldm


def run(root,arm):
    torch.set_float32_matmul_precision("highest");base=root/arm;os.environ["INERTIA_V1C"]=str(root/"weights"/(arm+".pt"))
    ctl=PaddedSensor(base);ref=base/"sensor_pairs.npz";frames=Path("/workspace/aktok/frames224")
    lookup={r["ep"]:r for r in json.loads((frames/"index.json").read_text())}
    with np.load(ref)as f:img=f["rgb"];expect=f["v1c"].reshape(len(img),-1);ids=f["episode_tick"]
    offsets=[lookup[int(ep)]["start"]+int(t)for ep,t in ids];full=np.load(root/"cache"/(arm+".npy"),mmap_mode="r")[offsets]
    result={}
    for size in (1,2,4,8,12,16,24,32,48,64):
        ctl.size=size;k=min(8,size)
        chunks=[ctl.encode(img[i:i+k],return_full=True)for i in range(0,len(img),k)]
        out=np.concatenate([v[0]for v in chunks]);h=np.concatenate([v[1]for v in chunks])
        pairs=np.stack([ctl.encode([v])[0]for v in img])
        offset=np.stack([ctl.encode([v],slot=size-1,peer="zeros")[0]for v in img])
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(3):ctl.encode(img[:k])
        torch.cuda.synchronize()
        result[str(size)]=dict(compact=difference(out,expect),full=difference(h,full),peer_max=float(abs(out.astype("f")-pairs.astype("f")).max()),slot_max=float(abs(out.astype("f")-offset.astype("f")).max()),seconds=(time.monotonic()-t)/3)
        print(arm,size,result[str(size)]["compact"],result[str(size)]["full"]["max_abs"],result[str(size)]["slot_max"],flush=True)
    atomic(root/"camera_precision"/arm/"batch_calibration.json",dict(source=sha(ref),arm=arm,results=result,scope="Independent source images only, before any motor endpoint. Reference full and compact features are the actual historical new-encoder 64-frame source export."))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("arm",choices=("ordered","static"));a=p.parse_args();run(a.root,a.arm)
