"""Fit option termination from its own measured futures and freeze both clocks' choices."""
import argparse
import json
from pathlib import Path
import torch
import gate

def predict(root):
    weights=torch.load(root/"gates.pt",map_location="cpu",weights_only=True)
    data=gate.load_data(root/"test_features.npz");ids=data["ids"].tolist();assert len(set(ids))==45
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    xs,av=gate.inputs(data,"cpu");rows={i:{} for i in ids}
    with torch.inference_mode():
        for kind in gate.KINDS:
            scores=[]
            for params in weights["models"]["handoff"][kind]:
                model=gate.Gate(kind,weights["norm"]).eval();model.load_state_dict(params)
                scores.append(model(*xs).reshape(-1,2))
            score=torch.stack(scores).mean(0);early,late=gate.hard(score,av)
            for i,rid in enumerate(ids):
                rows[rid][kind]=dict(choice="exit_15" if early[i] else "exit_55" if late[i] else "carry",
                    scores=score[i].tolist(),available=av[i].tolist())
    out=dict(rows=rows,weights=gate.file_hash(root/"gates.pt"),features=gate.file_hash(root/"test_features.npz"))
    (root/"decisions.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("path",type=Path);parser.add_argument("stage",choices=["fit","predict"])
    a=parser.parse_args();gate.KINDS=("signed","direct");gate.FAMILIES={"handoff":("exit_15","exit_55")}
    (gate.fit if a.stage=="fit" else predict)(a.path)
