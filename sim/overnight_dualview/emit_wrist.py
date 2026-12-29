"""Stream synchronized source-only wrist features from the prepared RunPod without creating a dataset there."""
import concurrent.futures
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from grasp_state import Features
from export_features import cells,project


ASSETS=Path("/workspace/aktok")
CONFIG=Path(__file__).parent/"dinov2_base_config.json"
ARMS=("ordered","static")


def send(archive,name,content):
    data=content if isinstance(content,bytes) else content.getvalue()
    meta=tarfile.TarInfo(name);meta.size=len(data)
    archive.addfile(meta,io.BytesIO(data))


def image(value):
    with Image.open(io.BytesIO(value["bytes"])) as im:
        return np.asarray(im.convert("RGB").resize((224,224),Image.Resampling.BICUBIC))


def read(row,idx=None,both=False):
    eid=row["id"]
    path=ASSETS/"data/libero_full/data"/f"chunk-{eid//1000:03}"/row["file"].replace(".npz",".parquet")
    columns=["wrist_image","task_index","frame_index","episode_index"]
    columns+=["image"] if both else []
    if idx is None:columns+=["state","actions"]
    tbl=pq.read_table(path,columns=columns)
    assert tbl.num_rows==row["T"]
    wanted=np.arange(tbl.num_rows) if idx is None else np.asarray(idx)
    tt=tbl.take(wanted.tolist()).to_pydict()
    assert np.array_equal(tt["frame_index"],wanted) and set(tt["task_index"])=={row["task"]} and set(tt["episode_index"])=={eid}
    wr=np.stack([image(v) for v in tt["wrist_image"]])
    if both:return wr,np.stack([image(v) for v in tt["image"]])
    return (wr,np.asarray(tt["state"],dtype="f"),np.asarray(tt["actions"],dtype="f")) if idx is None else wr


@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision("highest");torch.set_num_threads(1)
    nets={};src=Path(__file__).parent
    # Only small scripts and frame IDs live on the source filesystem. Checkpoints arrive on stdin and are loaded in memory.
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|") as incoming:
        for member in incoming:
            arm=Path(member.name).stem
            assert arm in ARMS
            ck=io.BytesIO(incoming.extractfile(member).read())
            nets[arm]=Features(ck,CONFIG).eval().cuda()
    assert set(nets)==set(ARMS)
    design=json.loads((src/"design.json").read_text())["splits"]
    index={e["ep"]:e for e in json.loads((ASSETS/"frames224/index.json").read_text())}
    train=[dict(r,T=index[r["id"]]["T"]) for r in design["train"]]
    val=[dict(r,T=index[r["id"]]["T"]) for r in design["validation"]]
    assert len(train)==1183 and len(val)==131 and sum(r["T"] for r in train+val)==171996
    ref=np.load(ASSETS/"frames224/all_img.npy",mmap_mode="r")
    reference=np.load(src/"sensor_pairs.npz");ids=reference["episode_tick"]
    mu=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]

    def features(img):
        ret={a:[] for a in ARMS}
        for t in range(0,len(img),64):
            v=img[t:t+64];n=len(v)
            if n<64:v=np.concatenate((v,np.repeat(v[-1:],64-n,axis=0)))
            x=torch.from_numpy(v).permute(0,3,1,2).contiguous().cuda().float()/255
            x=(x-mu)/sd
            with torch.autocast("cuda",dtype=torch.bfloat16):
                for a in ARMS:ret[a].append(nets[a](x)[:n].half().cpu().numpy())
        return {a:np.concatenate(v) for a,v in ret.items()}

    rows={r["id"]:r for r in train+val}
    wr0=[];fr0=[]
    for ep,t in ids:
        w,f=read(rows[int(ep)],[int(t)],True);wr0.append(w[0]);fr0.append(f[0])
    fr0=np.stack(fr0);wr0=np.stack(wr0)
    assert np.array_equal(fr0,reference["rgb"]) and np.array_equal(fr0,ref[[index[int(i)]["start"]+int(t) for i,t in ids]])
    print("Matched exterior bytes for all",len(ids),"synchronized references.",file=sys.stderr,flush=True)
    # Use precisely the source rows and within-episode timestamps used for the original exterior PCA.
    subset=train[::4]
    blocks=[]
    for r in subset:
        blocks.append(read(r,np.arange(0,r["T"],24)))
    support=features(np.concatenate(blocks));del blocks
    projections={}
    for arm in ARMS:
        pp={}
        for k,v in enumerate(cells(support[arm]),2):
            x=v.reshape(-1,v.shape[-1]).astype("d");mean=x.mean(0)
            cov=x.T@x/len(x)-np.outer(mean,mean)
            eig,basis=np.linalg.eigh(cov);keep=np.arange(len(eig)-1,len(eig)-33,-1)
            pp["mu"+str(k)]=mean.astype("f")
            pp["basis"+str(k)]=(basis[:,keep]/np.sqrt(eig[keep].clip(.001))).astype("f")
        projections[arm]=pp
    del support
    with tarfile.open(fileobj=sys.stdout.buffer,mode="w|") as out:
        ex=features(fr0);wr=features(wr0)
        for arm in ARMS:
            pp=projections[arm]
            buf=io.BytesIO();np.savez(buf,**pp);send(out,arm+"/wrist_projection.npz",buf)
            buf=io.BytesIO();np.savez(buf,front_rgb=fr0,wrist_rgb=wr0,episode_tick=ids,front_raw=ex[arm],wrist=project(wr[arm],pp));send(out,arm+"/pairs_raw.npz",buf)
        missing=set(json.loads((src/"missing.json").read_text()))
        jobs=[r for r in train+val if r["id"] in missing]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for chunk in range(0,len(jobs),6):
                pack=jobs[chunk:chunk+6]
                for row,(images,q,a) in zip(pack,pool.map(read,pack)):
                    eid=row["id"];part=features(images)
                    source=ASSETS/"encoder_v1c/features_all"/row["file"]
                    with np.load(source) as raw:
                        assert np.array_equal(raw["state"],q) and np.array_equal(raw["actions"],a),(eid,"actions/state")
                    buf=io.BytesIO()
                    np.savez(buf,**{k:project(part[k],projections[k]) for k in ARMS},q=q,a=a,episode=eid,task=row["task"])
                    send(out,"episodes/"+row["file"],buf)
                if chunk%60==0:print("Exported",min(chunk+6,len(jobs)),"/",len(jobs),file=sys.stderr,flush=True)
        send(out,"source_counts.json",json.dumps(dict(train=len(train),validation=len(val),source_frames=171996,
            paired_calibration_frames=len(ids),pca_training_episodes=len(subset),pca_training_frames=sum((r["T"]+23)//24 for r in subset),
            source_heldout_exposure=0,episode_identity_frame_indices_and_commands_verified=True)).encode())


if __name__=="__main__":main()
