"""Use source-only trajectories to exercise the exact training/evaluation APIs, independently of official weights."""
import json,shutil,time
import torch
from bank import Bank,R
from train import train
from observer import Observer
import evaluate
from tangent_retrieval import scenarios

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    cases=[json.loads(s) for s in (R/"manifest.jsonl").read_text().splitlines()]
    banks={}
    for split in ("train","validation"):
        groups=[]
        for row in cases:
            if row["split"]==split and row["group"] not in groups and all((R/"features"/split/(r["id"]+".npz")).is_file() for r in cases if r["group"]==row["group"]):
                groups.append(row["group"])
                if len(groups)==15:break
        ids={row["id"] for row in cases if row["group"] in groups};banks[split]=Bank(split,"cuda",ids)
    out=R/"technical_smoke";out.mkdir(exist_ok=True);shutil.copyfile(R/"protocol.json",out/"protocol.json")
    train("prefix_all",107,banks["train"],banks["validation"],steps=60,directory=out)
    ck=out/"prefix_all_s107.pt";doc=torch.load(ck,weights_only=True,map_location="cpu");model=Observer("prefix_all").cuda().eval();model.load_state_dict(doc["state"])
    evaluate.R=out;evaluate.one(ck,banks["validation"],"source_only")
    a,b,valid=scenarios(banks["validation"],model,True)
    print("Exact fit, inference, interventions and readout-null tangents",a.shape,b.shape,valid.sum(),flush=True)

if __name__=="__main__":main()
