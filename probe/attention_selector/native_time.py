"""Use only actual pre-fork images and one-pass weights to reconstruct time-aligned appearance."""
import argparse
from pathlib import Path
import numpy as np
import torch
from attention_motor import Refiner
from protocol import save,sha
from data import read,load_observed
from time_basis import artifacts,summary


def run(root,split,exposed,motor,device):
    frozen=Refiner.load(motor,device)
    x=load_observed(root/split/"observed.npz")
    sensor=read(root/split/"sensor_lock.json");rows=[]
    for i,k in enumerate(x["ids"]):
        file=exposed/(str(k)+".npz");assert sha(file)==sensor["all_exposed"][k]
        with np.load(file,allow_pickle=False) as f:
            assert str(f["model_sha"])==sha(motor)
            frozen.set_goal_text(str(f["instruction"]))
            assert np.array_equal(f["rgb5"][-3:],f["rgb"])
            rows.append(artifacts(frozen,f["rgb5"],x["z_obs"][i]))
    out=root/split/"time_features.npz";values={key:np.stack([r[key] for r in rows]) for key in rows[0]}
    with out.with_suffix(".part").open("wb") as f:np.savez_compressed(f,ids=x["ids"],**values)
    out.with_suffix(".part").replace(out)
    save(root/split/"time_verified.json",dict(features=sha(out),parent=sha(motor),sensor=sha(root/split/"observed.npz"),
        code=sha(Path(__file__).with_name("time_basis.py")),position=summary(values)),True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("split");p.add_argument("exposed",type=Path);p.add_argument("motor",type=Path);p.add_argument("--device",default="cpu")
    a=p.parse_args();torch.set_num_threads(1);run(a.root,a.split,a.exposed,a.motor,a.device)
