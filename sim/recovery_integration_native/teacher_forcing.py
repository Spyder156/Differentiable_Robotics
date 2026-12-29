"""Check the decoder on measured held-out corrective histories separately from physical closed loop."""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import numpy as np

def pack(root,path):
    cases=json.loads((root/"intent/protocol.json").read_text())["target"]
    with tarfile.open(path,"w")as tar:
        for rid in cases:
            for stage in ("early","late"):
                ref=root/"test/sealed"/f"{rid}_{stage}_retry.npz"
                with np.load(ref)as f:
                    d={k:f[k]for k in ("z","q","prev","a","ticks","fork","id","task_index")}
                d['stage']=stage;out=io.BytesIO();np.savez_compressed(out,**d)
                info=tarfile.TarInfo(ref.name);info.size=out.tell();out.seek(0);tar.addfile(info,out)

def evaluate(root):
    import torch
    sys.path.insert(0,str(root/"actor"))
    from native import read_actor
    from intention import load
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.14)
    actor=read_actor(root/"bidi_11.pt");token=load(root/"option/option11.pt")
    with np.load(root/"inputs/text_clip.npz")as f:
        language=torch.tensor((f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    stats=[];phase_edges=(0,8,32,64,10**6)
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|*")as tar,torch.inference_mode():
        for item in tar:
            with np.load(io.BytesIO(tar.extractfile(item).read()))as f:
                t=int(f['fork']);row=dict(id=str(f['id']),stage=str(f['stage']),eligible=t>=0)
                stats.append(row)
                if t<0:continue
                idx=int(f['task_index']);z=torch.as_tensor(f['z'],device="cuda");q=torch.as_tensor(f['q'],device="cuda")
                prev=torch.as_tensor(f['prev'],device="cuda");a=f['a'];n=len(a)
                when=np.r_[t,np.arange(t+(10-t%10),n,10)]
                times=torch.as_tensor(when,device="cuda");ix=(times[:,None]+torch.arange(-11,1,device="cuda")).clamp_min(0)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    memory=actor.mix(z[ix].float(),q[ix],prev[ix],ix,language[idx][None].expand(len(times),-1))
                    n0,_=token(actor,memory,None,None,None,None,None,active=False)
                    y0,_=token(actor,memory.half(),memory[:1,-1].half().expand(len(times),-1),q[times],
                               q[t:t+1].expand(len(times),-1),prev[times],times-t)
                    output=[actor.native(v.float()).cpu().numpy()for v in (n0,y0)]
                for name,plan in zip(("neutral","active"),output):
                    pred=np.concatenate([p[:min(n,(int(start)//10+1)*10)-int(start)]for p,start in zip(plan,when)])
                    assert len(pred)==n-t;ref=a[t:];windows={}
                    for lo,hi in zip(phase_edges,phase_edges[1:]):
                        end=min(hi,len(pred))
                        if lo>=end:continue
                        diff=pred[lo:end]-ref[lo:end];jaw=(pred[lo:end,6]>0)!=(ref[lo:end,6]>0)
                        windows[str(lo)]=dict(count=end-lo,arm_l1=float(np.abs(diff[:,:6]).mean()),jaw_error=float(jaw.mean()))
                    row[name]=windows
    assert len(stats)==180
    result={"rows":stats,"summary":{}}
    for name in ("neutral","active"):
        result["summary"][name]={}
        for lo in phase_edges[:-1]:
            group=[r[name][str(lo)] for r in stats if r['eligible']and str(lo)in r[name]]
            result["summary"][name][str(lo)]={k:float(np.mean([v[k]for v in group]))for k in ("arm_l1","jaw_error")}
    print(json.dumps(result,separators=(",",":")),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();s=p.add_subparsers(required=True,dest="mode")
    b=s.add_parser("pack");b.add_argument("root",type=Path);b.add_argument("output",type=Path)
    r=s.add_parser("evaluate");r.add_argument("root",type=Path)
    a=p.parse_args();pack(a.root,a.output) if a.mode=="pack" else evaluate(a.root)
