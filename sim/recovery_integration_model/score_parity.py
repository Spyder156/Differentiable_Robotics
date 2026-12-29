"""Verify archived batch decisions against singleton deployment and two actual streaming histories."""
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

from gate import FAMILIES,KINDS,Gate,file_hash,inputs,load_data
from motor import load_actor
from stream_clock import LiveClock


@torch.inference_mode()
def audit(root):
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    d=load_data(root/"test_features.npz");x,av=inputs(d,"cpu")
    contract=json.loads((root/"test_decisions.json").read_text());ids=d["ids"].tolist()
    assert ids==[r["id"]for r in contract["rows"]]
    packed=torch.load(root/"gates.pt",map_location="cpu",weights_only=True)
    stats={}
    for family,branches in FAMILIES.items():
        stats[family]={}
        for name in KINDS:
            heads=[]
            for state in packed["models"][family][name]:
                m=Gate(name,packed["norm"]).eval();m.load_state_dict(state);heads.append(m)
            errors=[];margins=[];decision_mismatches=[]
            for i,row in enumerate(contract["rows"]):
                output=[]
                for j,phase in enumerate(("early","late")):
                    k=2*i+j;v=torch.tensor([float(m(*(a[k:k+1]for a in x)))for m in heads])
                    reference=row[family][name]["per_seed"][phase]
                    errors.extend(abs(float(a)-b)for a,b in zip(v,reference));mean=float(v.mean());output.append(mean)
                    if av[i,j]:margins.append(abs(mean))
                choice=branches[0] if av[i,0]and output[0]>0 else branches[1] if av[i,1]and output[1]>0 else "carry"
                if choice!=row[family][name]["choice"]:decision_mismatches.append(row["id"])
            stats[family][name]=dict(singleton_max_per_seed_error=max(errors),minimum_eligible_ensemble_margin=min(margins),
                                      choices_mismatching=decision_mismatches)
    actor=load_actor(root/"inputs/bidi_11.pt").eval();streams={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|*")as files:
        for item in files:
            if not item.isfile():continue
            with np.load(io.BytesIO(files.extractfile(item).read()))as f:
                uid=str(f["id"]);index=ids.index(uid);clock=LiveClock([],actor,d["language"][index]);held=launch=None
                actions={int(t):p for t,p in zip(f["launch"],f["proposal"])}
                times={int(t):j for j,t in enumerate((f["early"],f["late"]))if int(t)>=0}
                errors=[]
                for t,(z,q,p)in enumerate(zip(f["z"],f["q"],f["prev"])):
                    clock.observe(z,q,p,t,held,launch)
                    if t in times:
                        j=times[t];h,b,a,lang=clock.raw()
                        assert torch.equal(b[0],torch.from_numpy(d["queue"][index,j])) and torch.equal(a[0],torch.from_numpy(d["age"][index,j]))
                        errors.append(float((h[0]-torch.from_numpy(d["emission"][index,j])).abs().max()))
                    if t in actions:held=actions[t];launch=t
                streams[uid]=dict(opportunities=len(errors),maximum_token_error=max(errors,default=0))
    assert set(streams)=={ids[0],ids[-1]} and max(r["maximum_token_error"]for r in streams.values())<1e-6
    print(json.dumps(dict(archived_choice_sha=file_hash(root/"test_decisions.json"),whole_roster=stats,raw_first_and_last_registered=streams),indent=2))


if __name__=="__main__":audit(Path(sys.argv[1]))
