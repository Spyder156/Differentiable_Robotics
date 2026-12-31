"""Blind same-weight comparison after replacing only earlier images with the latest stereo pair."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from attention_motor import Refiner
from mixer import ReturnMixer,camera_tokens
from run import BRANCHES,choose,digest,get_labels,load_sensors,write_json


@torch.no_grad()
def seal(native,root,parent):
    original=json.loads((root/"held_lock.json").read_text());train=json.loads((root/"training.json").read_text())
    data=load_sensors(native,"test",parent);assert data["ids"]==original["ids"] and data["digests"]==original["digests"]
    visual,physical,context=data["tensor"]
    static=visual[:,-1:].expand_as(visual).clone()
    # The common-position camera encoder is frame-local. Verify that the repeated
    # image equivalence is true for actual stereo pairs on both ends of the roster.
    checked=[]
    for i in sorted(set((0,len(visual)-1))):
        with np.load(native/"forks/test/exposed"/(data["ids"][i]+".npz")) as z:
            parent.set_goal_text(str(z["instruction"]));images=np.repeat(z["rgb9"][-1:][None],5,axis=1)
            raw=camera_tokens(parent,torch.as_tensor(images),parent.goal_table[parent.goal_index][None])[0]
            err=float((raw-static[i]).abs().max());assert err<2e-5
            checked.append(dict(id=data["ids"][i],max_input_difference=err))
    scores={};choices={};alignment={}
    for mode,prices in train["thresholds"].items():
        pred=[];true=[]
        for seed in (11,22,33):
            name=f"{mode}_{seed}";p=root/"fit"/(name+".pt");assert digest(p)==train["models"][name]["sha256"]
            net=ReturnMixer(parent,mode.endswith("turn")).eval();net.load_state_dict(torch.load(p,weights_only=True))
            pred.append(net(static,physical,context).numpy());true.append(net(visual,physical,context).numpy())
        v=np.mean(pred,axis=0);u=np.mean(true,axis=0)
        err=float(np.max(np.abs(u-np.asarray(original["scores"][mode]))));assert err<2e-5
        scores[mode]=v.tolist();alignment[mode]=err
        for q,threshold in prices.items():
            choices[f"{mode}_budget{q}"]=np.stack([choose(v[:,a],data["ids"],float(q)) for a in range(2)],axis=1).tolist()
            choices[f"{mode}_online{q}"]=(v>threshold).tolist()
    write_json(root/"history_lock.json",dict(original=digest(root/"held_lock.json"),weights=digest(root/"training.json"),
        ids=data["ids"],all_ids=data["all_ids"],digests=data["digests"],scores=scores,choices=choices,latest_repeat_checks=checked,
        authentic_locked_score_max_difference=alignment,ablation="Only older images replaced with latest real stereo views. All measured robot positions, previous actions, active plan, instruction and timing held fixed."))


def grade(native,root):
    true=json.loads((root/"held_lock.json").read_text());abl=json.loads((root/"history_lock.json").read_text());assert abl["original"]==digest(root/"held_lock.json")
    ix,y,carry=get_labels(true,native/"forks/test/rewards.json");y=y.numpy().astype(int)
    groups=np.array([m["group"] for m in true["meta"]])[ix];unique=np.unique(groups);den=np.array([(groups==g).sum() for g in unique])
    draw=np.random.default_rng(1441).integers(0,len(unique),size=(5000,len(unique)));out={}
    for key,choices in abl["choices"].items():
        new=np.asarray(choices)[ix];old=np.asarray(true["choices"][key])[ix]
        auth=carry[:,None]+old*y;repeat=carry[:,None]+new*y;d=auth-repeat
        sums=np.stack([d[groups==g].sum(0) for g in unique]);boot=sums[draw].sum(1)/den[draw].sum(1)[:,None]
        out[key]=dict(authentic_goals=auth.sum(0).tolist(),repeated_goals=repeat.sum(0).tolist(),authentic_offers=old.sum(0).tolist(),
            repeated_offers=new.sum(0).tolist(),changed_placement=(old!=new).sum(0).tolist(),authentic_gains=(d>0).sum(0).tolist(),
            authentic_losses=(d<0).sum(0).tolist(),task_interval=np.quantile(boot,[.025,.975],axis=0).T.tolist())
    write_json(root/"history_results.json",dict(lock=digest(root/"history_lock.json"),strict=len(ix),policies=out))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("seal","grade"));p.add_argument("native",type=Path);p.add_argument("out",type=Path);p.add_argument("parent",type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    if a.mode=="seal":seal(a.native,a.out,Refiner.load(a.parent))
    else:grade(a.native,a.out)
