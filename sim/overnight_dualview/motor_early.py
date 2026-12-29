"""Train the repeated-camera controls early and verify exact equality to the paired source."""
import argparse
import json
import os
import shutil
from pathlib import Path
import numpy as np
from motor_design import SEEDS,sha,write
from motor_fit import ViewBank,merge


def prepare(root,arm):
    shadow=root/"early"
    for name in ("actor_runtime","inputs"):
        link=shadow/name
        if not link.exists():link.symlink_to(root/name,target_is_directory=True)
    (shadow/"source").mkdir(exist_ok=True)
    for name in ("design.json","motor_protocol.json"):
        link=shadow/"source"/name
        if not link.exists():link.symlink_to(root/"source"/name)
    target=shadow/"source/data"/arm/"episodes";target.mkdir(parents=True,exist_ok=True)
    design=json.loads((root/"source/design.json").read_text())["splits"]
    producer=json.loads((shadow/"front_digests.json").read_text())
    for row in design["train"]+design["validation"]:
        name=row["file"];orig=shadow/"front_episodes"/name;dest=target/name
        assert sha(orig)==producer[name]
        with np.load(orig)as f:
            front,q,a=f["inertia"],f["q"],f["a"]
        z=merge(front,front,"repeat")
        with dest.with_suffix(".part").open("wb")as stream:np.savez(stream,v1c_repeat=z,q=q,a=a)
        dest.with_suffix(".part").replace(dest)
    assert len(producer)==len(list(target.glob("*.npz")))==1314
    (shadow/"prepared").write_text("1314 original exterior recordings digest-checked and packed with the frozen repeat input\n")


def adopt(root,arm):
    base=root/"outputs"/arm;shadow=root/"early/outputs"/arm
    bank=ViewBank(root,arm,"repeat")
    current=dict(protocol=sha(root/"motor_protocol.json"),arm=arm,view="repeat",source=bank.hashes)
    prior=json.loads((shadow/"source_repeat.json").read_text())
    assert current==prior, "The early-control data do not match the actual synchronized full source"
    assert sha(root/"motor_protocol.json")==sha(root/"early/motor_protocol.json")
    write(base/"source_repeat.json",current,True)
    receipts={}
    for seed in SEEDS:
        name=f"repeat_{seed}";receipt=shadow/"models"/(name+".json")
        if not receipt.exists():continue
        rec=json.loads(receipt.read_text());source=receipt.with_suffix(".pt")
        assert rec["source"]==sha(base/"source_repeat.json") and rec["weights"]==sha(source)
        assert rec["protocol"]==sha(root/"motor_protocol.json")
        weight=base/"models"/source.name
        if not weight.exists():
            tmp=weight.with_suffix(".adopt");shutil.copyfile(source,tmp);tmp.replace(weight)
        assert sha(weight)==rec["weights"]
        write(weight.with_suffix(".json"),rec,True)
        receipts[name]=rec["weights"]
    assert receipts
    write(base/"early_control_parity.json",dict(arm=arm,protocol=sha(root/"motor_protocol.json"),
          old_front_file_manifest=sha(root/"early/front_digests.json"),early_and_synchronized_split_digests=bank.hashes,
          fitted_weights=receipts,source_proof="The entire chronological repeat-visual and q/action bytes on all original 1314 full demonstration records match the later actual dual-source reader in both motor splits."),True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cmd",choices=("prepare","adopt"));p.add_argument("root",type=Path);p.add_argument("arm");a=p.parse_args()
    (prepare if a.cmd=="prepare" else adopt)(a.root,a.arm)
