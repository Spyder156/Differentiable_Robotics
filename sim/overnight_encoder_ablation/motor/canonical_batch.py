"""Use the exact source batch arithmetic for both arms and both camera precisions."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch

from design import ARMS,atomic,sealed,sha
from precision_native import difference
from sensor import RegionalCamera

SIZE=64


class CanonicalBF16(RegionalCamera):
    precision="bf16"

    @torch.inference_mode()
    def encode(self,frames):
        frames=list(frames);n=len(frames);assert 0<n<=SIZE
        photos=[np.asarray(Image.fromarray(x).resize((224,224),Image.Resampling.BICUBIC))for x in frames]
        photos.extend([photos[-1]]*(SIZE-n))
        x=torch.from_numpy(np.stack(photos)).permute(0,3,1,2).contiguous().cuda().float()/255
        oldc=torch.backends.cudnn.allow_tf32;oldm=torch.backends.cuda.matmul.allow_tf32
        try:
            if self.precision=="fp32":torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.precision=="bf16"):
                h=self.net((x-self.mean)/self.dev).half().float()
            mu,bs,mp,bp=self.p
            # The PCA also sees a fixed physical tensor shape, including when only one camera is live.
            projected=torch.cat([((h[:,:256]-mu)@bs)[:,None],(h[:,256:].reshape(SIZE,16,128)-mp)@bp],1)
            return projected.flatten(1).half()[:n].cpu().numpy()
        finally:
            torch.backends.cudnn.allow_tf32=oldc;torch.backends.cuda.matmul.allow_tf32=oldm


class CanonicalFP32(CanonicalBF16):
    precision="fp32"


def register(root):
    source=Path(__file__);dest=root/"source_batch_protocol.json"
    if not dest.exists():
        assert all(not list((root/arm/"native").glob("*.npz"))for arm in ARMS)
        assert all(not list((root/"camera_precision"/arm/"native").glob("*.npz"))for arm in ARMS)
    data=dict(base_motor=sha(root/"motor_protocol.json"),base_crossover=sha(root/"camera_precision/protocol.json"),program=sha(source),
        batch=SIZE,source_selection="Source photographs only. Original static-camera minimum cosine failed the registered threshold at batch 8. At batch 64 the captured full static features reproduce source-exported full features byte-for-byte. Both encoders, all 3 fit seeds and both native camera arithmetic levels now use source batch 64. Keep original BF16-source representations, PCA, ACT checkpoint training and every native start. Original 8-batch source audits remain in camera_precision/{arm}/source.json.",
        arithmetic="Repeated last observed image pads to 64 independent samples, identical batch cardinality under BF16 and FP32. Compute whole padded PCA in FP32 then store FP16 before taking active images. All original source thresholds and common-input checks retained. Extra padded slots have no policy, history or action.",
        references={a:sha(root/"camera_precision"/a/"batch_calibration.json") for a in ARMS})
    sealed(dest,data);return sha(dest)


@torch.inference_mode()
def certify(root,arm):
    revision=register(root);base=root/arm;study=root/"camera_precision"/arm;ref=base/"sensor_pairs.npz";out=study/"source64.json"
    if out.exists():
        x=json.loads(out.read_text());assert x["source_batch_protocol"]==revision
        return
    torch.set_float32_matmul_precision("highest");os.environ["INERTIA_V1C"]=str(root/"weights"/(arm+".pt"))
    cam=CanonicalBF16(base,"v1c")
    with np.load(ref)as f:imgs=f["rgb"];truth=f["v1c"].reshape(len(imgs),544);ids=f["episode_tick"].tolist()
    data={};timings={};peer={}
    for precision in ("bf16","fp32"):
        cam.precision=precision
        z=np.concatenate([cam.encode(imgs[j:j+8])for j in range(0,len(imgs),8)])
        singles=np.stack([cam.encode([v])[0]for v in imgs]);peer[precision]=float(np.abs(z.astype("f")-singles.astype("f")).max());data[precision]=z
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(6):cam.encode(imgs[:8])
        torch.cuda.synchronize();timings[precision]=(time.monotonic()-t)/6
    stats={k:difference(v,truth)for k,v in data.items()}
    assert stats["bf16"]["minimum_cos"]>.994 and stats["bf16"]["centered_relative"]<.13 and peer["bf16"]<.0001,(stats,peer)
    assert peer["fp32"]<.0001,peer
    info=dict(arm=arm,reference=sha(ref),ids=ids,camera=sha(root/"weights"/(arm+".pt")),projections=sha(base/"data/projections.npz"),
              source_batch_protocol=revision,comparison=stats,live_pair=difference(data["fp32"],data["bf16"]),peers_max_abs=peer,seconds_per_source_padded_batch=timings)
    sealed(out,info)
    # Original native freeze links this receipt directly into the deployment lock.
    sealed(base/"motor_camera_parity.json",dict(source_batch_protocol=revision,actual_batch=SIZE,source64=sha(out),reference=info["reference"],encoder=info["camera"],projection=info["projections"],**stats["bf16"],peer_max_abs=peer["bf16"]))
    print(arm,stats,timings,peer,flush=True)


def native(root,arm,seed,mode,width):
    certify(root,arm);os.environ["INERTIA_V1C"]=str(root/"weights"/(arm+".pt"))
    if mode=="bf16":
        import deploy_motor as engine
        engine.RegionalCamera=CanonicalBF16
        engine.parity=certify
        engine.run(root,arm,seed,width,22740)
    else:
        import precision_native as engine
        engine.PrecisionCamera=CanonicalFP32
        engine.source_check=certify
        original_seal=engine.sealed
        def link_actual_input(path,values):
            if path.parent.name=="locks":
                values=dict(values,source_batch_protocol=sha(root/"source_batch_protocol.json"),source64=sha(root/"camera_precision"/arm/"source64.json"),actual_padded_batch=SIZE)
            original_seal(path,values)
        engine.sealed=link_actual_input
        engine.deploy(root,arm,seed,width,22740)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("register","certify","native"));p.add_argument("root",type=Path);p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int,choices=(11,22,33));p.add_argument("--mode",choices=("bf16","fp32"));p.add_argument("--width",type=int,default=8);a=p.parse_args()
    if a.command=="register":register(a.root)
    elif a.command=="certify":certify(a.root,a.arm)
    else:native(a.root,a.arm,a.seed,a.mode,a.width)
