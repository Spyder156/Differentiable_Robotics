"""Create an independent receipt for every streamed artifact without reading held-out rewards."""
import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
from verify import audit,file_hash

def parity_records(root):
    runs=root/"source/parity/original_11_fixed";out={}
    for p in sorted(runs.glob("*.npz")):
        ref=root/"source/branches"/(p.stem+"_carry.npz")
        with np.load(ref)as a,np.load(p)as b:
            d={}
            for k in ("initial","a","launch","proposal","q","z","physics","front_hash","wrist_hash","success"):
                x,y=a[k],b[k];d[k]=dict(equal=bool(np.array_equal(x,y)),shape_a=list(x.shape),shape_b=list(y.shape))
                if x.shape==y.shape and x.ndim:d[k]["different_elements"]=int(np.count_nonzero(x!=y))
            out[p.stem]=d
    return out

def store(path,value):
    temp=path.with_suffix(".part");temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");temp.replace(path)

def archive(root):
    for split,n in (("source",300),("test",450)):
        folder=root/split/("branches"if split=="source"else"sealed")
        while len(list(folder.glob("*.npz")))!=n:time.sleep(6)
        data=audit(root,split);store(root/(split+"_verified.json"),data)
        if split=="source":
            repro=parity_records(root);assert len(repro)==2
            store(root/"live_source_parity.json",repro)
            from contact_timing import audit as contact
            store(root/"source_timing_audit.json",contact(root,"source"))
    source=Path(__file__).parent;code=root/"portable_source";code.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix in (".py",".html",".md"):shutil.copy2(path,code/path.name)
    refpath=root.parent.parent/"overnight_physics/encoder_ablation/recovery_early/inputs"
    actorpath=root.parent.parent/"overnight_physics/actor"
    dependencies=[actorpath/"models/bidi_11.pt",*[actorpath/"inputs"/k for k in ("grasp_state.py","dinov2_base_config.json","tasks.json","text_clip.npz","source_pixels.npz")],
                  *[actorpath/"code"/(k+".py")for k in ("actor","native","register")],refpath/"protocol.json",
                  refpath/"recovery/protocol.json",refpath/"recovery/reference_matcher.py",refpath/"code/collect.py",refpath/"code/recovery_native.py",
                  *sorted((refpath/"recovery/refs").glob("*.npz"))]
    store(root/"primary_receipt.json",dict(protocol=file_hash(root/"protocol.json"),controls_protocol=file_hash(root/"controls_protocol.json"),
         source=file_hash(root/"source_verified.json"),test=file_hash(root/"test_verified.json"),rollouts=750,source_histories=60,test_histories=90,
         source_camera_parity=file_hash(root/"camera_parity.json"),live_source_parity=file_hash(root/"live_source_parity.json"),
         dependencies={str(p):file_hash(p)for p in dependencies},portable={p.name:file_hash(p)for p in code.iterdir()}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);archive(p.parse_args().root)
