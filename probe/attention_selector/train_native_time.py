"""Lock return-trained common-position vs relative and static diagnostic utility models."""
import argparse
from pathlib import Path
import numpy as np
from features import sample
from data import load_observed,reward_rows,training_labels,read
from secondary import train
from protocol import OPTIONS,save,sha


def readtime(root,s):
    f=root/s/"time_features.npz";assert sha(f)==read(root/s/"time_verified.json")["features"]
    with np.load(f,allow_pickle=False)as z:return {k:z[k] for k in z}


def run(root):
    parts=[]
    for s in ("fit","validation"):
        x=load_observed(root/s/"observed.npz");z=readtime(root,s)
        assert np.array_equal(x["ids"],z["ids"])
        y,valid=training_labels(x,reward_rows(root/s/"rewards.json"))
        parts.append((sample(x,valid),sample(z,valid),y[valid]))
    (a,za,y),(b,zb,v)=parts
    train(root/"time_models",a,b,za,zb,y,v,("common_turn","static_turn"),OPTIONS)
    save(root/"time_models/lineage.json",dict(primary=sha(root/"models/weights_lock.json"),models=sha(root/"time_models/model_lock.json"),
        features={s:sha(root/s/"time_verified.json") for s in ("fit","validation")}),True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);run(p.parse_args().root)
