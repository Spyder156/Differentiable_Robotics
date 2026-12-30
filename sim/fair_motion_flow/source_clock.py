"""Align public source commands to the original raw LIBERO demonstrations by value."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import requests

ROOT=Path("/workspace/fair_flow")
REV="f13aa24a3da8c43c7225569f28c562979fa0e35a"


def key(row):
    return np.asarray(np.round(row[:6].astype(np.float64),5)*1e5,dtype=np.int32).tobytes()


def main():
    base="https://huggingface.co"
    index=requests.get(base+"/api/datasets/yifengzhu-hf/LIBERO-datasets/revision/"+REV,timeout=30)
    index.raise_for_status();files=[f["rfilename"] for f in index.json()["siblings"] if f["rfilename"].endswith(".hdf5")]
    chosen=[sorted(f for f in files if f.startswith("libero_"+suite+"/"))[0] for suite in ("object","spatial","goal")]
    root=ROOT/"source_clock";root.mkdir(exist_ok=True)
    records=[]
    manifest=json.loads((ROOT/"episodes.json").read_text())
    source=[]
    for row in manifest:
        with np.load(ROOT/"data"/f"ep{row['id']}.npz") as z:source.append((row,[key(x) for x in z["a"]]))
    for name in chosen:
        path=root/Path(name).name
        if not path.exists():
            temp=path.with_suffix(".part")
            with requests.get(base+"/datasets/yifengzhu-hf/LIBERO-datasets/resolve/"+REV+"/"+name,stream=True,timeout=(30,150)) as resp:
                resp.raise_for_status()
                with temp.open("wb") as handle:
                    for block in resp.iter_content(1<<20):handle.write(block)
            temp.replace(path)
        with h5py.File(path,"r") as raw:
            group=raw["data"];frequency={}
            for k,v in group.attrs.items():
                if k in ("env_args","env_info","problem_info"):
                    try:
                        cfg=json.loads(v)
                        frequency[k]=cfg.get("env_kwargs",cfg).get("control_freq")
                    except (ValueError,TypeError,AttributeError):pass
            mapping={};repeated=set()
            for demo in group:
                if "actions" not in group[demo]:continue
                acts=group[demo]["actions"][:]
                for t,u in enumerate(acts):
                    s=key(u)
                    if s in mapping:repeated.add(s)
                    else:mapping[s]=(demo,t)
            for s in repeated:mapping.pop(s,None)
            for row,actions in source:
                hits=[(i,mapping[a]) for i,a in enumerate(actions) if a in mapping]
                if len(hits)<max(20,.6*len(actions)):continue
                ids={m for _,(m,_) in hits}
                if len(ids)!=1:continue
                deltas=[b[1][1]-a[1][1] for a,b in zip(hits,hits[1:]) if b[0]-a[0]==1]
                hist={str(j):deltas.count(j) for j in sorted(set(deltas))}
                records.append(dict(source_episode=row["id"],task=row["task"],raw_file=name,
                                    raw_demo=next(iter(ids)),unique_action_hits=len(hits),episode_frames=len(actions),
                                    consecutive_correspondence=hist,raw_frequency_attributes=frequency))
            print(name,"cumulative matched episodes",len(records),flush=True)
    rec=dict(original_revision=REV,source_revision="a4336d589d589045d1c56423ffdf3b88a0e19b1f",
             selection="Lexicographically first public HDF5 file in each of the three familiar suites. Require >=60% or 20 unique unambiguous 6-axis command matches to the same raw demo.",
             records=records)
    (ROOT/"source_clock_receipt.json").write_text(json.dumps(rec,indent=2))


if __name__=="__main__":main()

