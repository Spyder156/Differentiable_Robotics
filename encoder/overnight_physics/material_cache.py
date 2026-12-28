"""Cache the immutable eleven camera blocks and complete source-specific material labels."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from streams import FrameReader,wait,write,digest
from material_model import VisualTail,penultimate


@torch.inference_mode()
def store(rgb,reader,tail,folder):
    folder.mkdir(exist_ok=True,parents=True)
    # Immutable trunk outputs are reproducible from local HDD source RGB or the archived native trajectories.
    store=np.lib.format.open_memmap(folder/"hidden.npy",mode="w+",shape=(len(rgb),257,768),dtype=np.float16)
    scene=[];dense=[]
    for k in range(0,len(rgb),12):
        h=penultimate(reader,rgb[k:k+12]);c,p=tail(h)
        store[k:k+len(h)]=h.cpu().numpy();scene.append(c.half().cpu().numpy());dense.append(p.half().cpu().numpy())
    store.flush();del store
    return dict(scene=np.concatenate(scene),patch=np.concatenate(dense))


def prepare(root):
    work=Path("/tmp/nightcam_panels");work.mkdir(exist_ok=True)
    journal=root/"results/material";journal.mkdir(exist_ok=True,parents=True)
    reader=FrameReader(root);tail=VisualTail(reader).eval();torch.set_num_threads(1)
    protocol=json.loads((journal/"protocol.json").read_text());registered=protocol["rows"]
    inds=json.loads((root/"core/previous_split.json").read_text());src=set(inds["source_ids"])
    demos=[]
    for task in range(40):
        f=root/"shards"/f"task_{task}.npz"
        with np.load(f) as d:
            idx=d["index"];rgbs=d["rgb"];qa=d["q"];ac=d["actions"];candidates={}
            for i,(sp,t,ep,st) in enumerate(idx):
                assert int(t)==task
                part=("train" if task in src else "calibration") if int(sp)==0 else "familiar" if int(sp)==1 and task in src else "withheld" if int(sp)==2 else "calibration"
                candidates.setdefault(part,[]).append(i)
            for part,ix in candidates.items():
                ix=sorted(ix,key=lambda k:hashlib.sha256(("material-demo-window/"+str(idx[k].tolist())).encode()).digest())[:(10 if part=="train" else 5)]
                for j in ix:
                    name=f"demo_{task:02}_{j:03}";folder=work/name;record=dict(key=name,part=part,task=str(task),kind="demo",n=28,index=idx[j].tolist());demos.append(record)
                    if (folder/"labels.npz").exists():continue
                    aux=store(rgbs[j],reader,tail,folder);np.savez(folder/"labels.npz",**aux,q=qa[j],action=ac[j])
        print("demo trunk",task,flush=True)
    write(journal/"demo_cache.json",dict(rows=demos,sha={f.name:digest(f) for f in sorted((root/"shards").glob("task_*.npz"))},precision="BF16 immutable first eleven v1c blocks, FP16 saved tokens, BF16 final transformer and FP32 original projection"))
    finished={}
    while len(finished)<len(registered):
        progress=False
        for row in registered:
            name=row["key"];source=root/"material_data"/(name+".npz");folder=work/name
            if name in finished or not source.exists():continue
            if not (folder/"labels.npz").exists():
                with np.load(source) as d:
                    rgb=d["rgb"];opt=d["rgb_opt"];aux=store(np.concatenate([rgb,opt]),reader,tail,folder)
                    np.savez(folder/"labels.npz",**aux,**{k:d[k] for k in ("ticks","opt_ticks","pair","forward","backward","valid_forward","valid_backward","q","action","contact","photometric","opt_px")})
            finished[name]=digest(source);progress=True
            if len(finished)%12==0:print("material cached",len(finished),flush=True)
        if not progress:time.sleep(5)
    write(journal/"material_cache.json",dict(files=finished,demo=digest(journal/"demo_cache.json"),source=digest(journal/"protocol.json"),camera=digest(root/"core/encoder_v1c_step6000.pt"),code=digest(Path(__file__))))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);prepare(p.parse_args().root)
