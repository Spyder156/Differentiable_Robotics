"""Fit source-only clocks and lock decisions on completed causal test features."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import gate


FAMILY={"act_query":("early_refresh","late_refresh")}


def predict(root):
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(root/"gates.pt",map_location="cpu",weights_only=True)
    d=gate.load_data(root/"test_features.npz");x,available=gate.inputs(d,"cpu")
    ids=d["ids"].tolist();assert len(ids)==len(set(ids))==45
    rows={uid:{"id":uid,"available":available[i].tolist(),"methods":{}}for i,uid in enumerate(ids)}
    with torch.no_grad():
        for name in gate.KINDS:
            predictions=[]
            for state in ck["models"]["act_query"][name]:
                head=gate.Gate(name,ck["norm"]).eval();head.load_state_dict(state)
                predictions.append(head(*x).reshape(-1,2))
            scores=torch.stack(predictions)
            e,l=gate.hard(scores.mean(0),available)
            for i,uid in enumerate(ids):
                rows[uid]["methods"][name]=dict(early=scores[:,i,0].tolist(),late=scores[:,i,1].tolist(),
                             choice="always_early" if e[i]else "always_late" if l[i]else "fixed")
    pe,pl=ck["source_rates"]["act_query"]
    for i,uid in enumerate(ids):
        seed=int.from_bytes(hashlib.sha256(("same-actuator|"+uid).encode()).digest()[:8],"little")
        u,v=np.random.default_rng(seed).random(2)
        rows[uid]["methods"]["source_random"]=dict(choice="always_early" if available[i,0]and u<pe else "always_late" if available[i,1]and v<pl else "fixed")
    (root/"decisions.json").write_text(json.dumps(dict(rows=list(rows.values()),weights_sha256=gate.file_hash(root/"gates.pt"),
                source=gate.file_hash(root/"source_manifest.json"),features=gate.file_hash(root/"test_features.npz")),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("fit","predict"));p.add_argument("root",type=Path)
    a=p.parse_args();gate.FAMILIES=FAMILY
    (gate.fit if a.mode=="fit"else predict)(a.root)
