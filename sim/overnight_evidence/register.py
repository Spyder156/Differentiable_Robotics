"""Register physical acquisition contrasts from verified, distinct source demonstration starts."""
from pathlib import Path
import argparse,collections,hashlib,json,shutil
import numpy as np

def stamp(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main(base):
    root=base/"overnight_physics/evidence";out=root/"sources";out.mkdir(parents=True,exist_ok=True)
    inp=base/"continuity_acquisition";groups=collections.defaultdict(list)
    for p in sorted((inp/"result").glob("*__normal.npz")):
        with np.load(p) as f:
            if not bool(f["goal"]):continue
            tgt=[]
            for ix in f["terminals"]:
                n=str(f["objects"][ix]);gr=f["grasp"][:,ix];held=gr&(f["rise"][:,ix]>=.025)
                ticks=np.flatnonzero(held)
                if not len(ticks):continue
                up=int(ticks[0]);g=up
                while g>0 and gr[g-1]:g-=1
                a=f["actions"][:,6];cl=np.flatnonzero((a>0)&(np.r_[-1,a[:-1]]<=0));cl=cl[cl<=g+2]
                close=int(cl[-1]) if len(cl) else g
                tgt.append(dict(object=n,grasp=g,up=up,close=close,decision=min(up+6,len(a)-1)))
            if tgt:groups[(str(f["suite"]),int(f["task"]),int(f["init"]))].append((p,tgt))
    rows=[]
    for (s,t,i),v in sorted(groups.items()):
        p,targets=v[0];key=p.stem.split("__")[0]
        with np.load(inp/"inputs"/(key+".npz")) as f:actions=f["actions"].astype(np.float32)
        with np.load(p) as f:source_q=f["q"].astype(np.float32)
        name=f"{s}_{t}_{i}";fout=out/(name+".npz");np.savez_compressed(fout,action=actions,source_q=source_q)
        rows.append(dict(key=name,suite=s,task=t,source_init=i,targets=targets,origin=key,hash=stamp(fout)))
    hold=["10_5","10_7","10_9","goal_2"];train=[0,2,4,6,8,10,12,16,19,20,22,24]
    val=[1,5,11,15];seen=[3,7,13,17,23,25];new=[26,27,28,29,30,31,32,33]
    modes=["nominal","offset_near","offset_far","slick","slip"]
    cases=[]
    for r in rows:
        task=f"{r['suite']}_{r['task']}"
        for j,target in enumerate(r["targets"]):
            for split,starts in ([("newtask",new)] if task in hold else [("train",train),("validation",val),("newlayout",seen)]):
                for i in starts:
                    group=f"{r['key']}_{j}_i{i:02}";seed=int(hashlib.sha256(("layout/"+group).encode()).hexdigest()[:8],16)
                    for m in modes:
                        cases.append(dict(id=group+"_"+m,group=group,task_name=task,case=r["key"],target_idx=j,init=i,seed=seed,mode=m,split=split))
    (root/"manifest.jsonl").write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in cases))
    doc=dict(sources=rows,held_out_tasks=hold,train_inits=train,validation_inits=val,newlayout_inits=seen,newtask_inits=new,modes=modes,counts=dict(collections.Counter(x["split"] for x in cases)),
        reference="One previously actually successful ACT or pi0.5 control tape per instruction and distinct native source initialization. All target phases whose true held rise reached 25 mm in that source are included. A tape can include two distinct object phases.",
        pairing="Every mode in a group shares a native task, starting state, reference command tape and target phase. offset_near / far displace only the intended object horizontally at reset by a seeded 12–23 / 36–60 mm; the other two keep nominal initial pose. slick lowers finger+object contact friction near closure; slip temporarily lowers friction and adds a source-locked short force pulse after expected grasp. Geometry, perturbation and truth never enter a recognition model.",
        labels="Firmware command sign is never ground truth. Native named bilateral contacts, held rise >=25mm for >=3 ticks up to source-relative decision, false release after a sustained held lift, placement and each official predicate reported separately. Labels kept in truth subgroup on disk. Time relative to source command tape is available identically in all arms.",
        primary="Score successes against failures of the same commanded motion, grouping by physical scene+native init; retain all groups and report informative pair counts for each specific intervention. Fixed task-held-out identities (book, soup/cream cheese, yellow mug, wine) and disjoint initialization IDs; report rank/accuracy, raw counts, bootstrap scientific units. No selection from held-out scores.",
        models="Three training seeds 11,22,33; causal and observed-prefix bidirectional transformer using matched goal, cameras, q and previous control; last-frame, command-only, just arm kinematics, full proprio, camera-only, time and video shuffles, revised past tokens with later real frames. Matched source-only checkpoints and validation selection. Additional counterfactual alternative-object questions on multi-target episodes.",
        archive="Agent-facing RGB/T and wrist/T are ordinary exterior and wrist cameras (128x128), q8 measured current xyz/axis-angle/finger joints, applied7 is post-observation. Raw target states and contact labels only for scoring; disabled in live policy.")
    (root/"protocol.json").write_text(json.dumps(doc,indent=2)+"\n")
    print(len(rows),"tapes",sum(len(x['targets']) for x in rows),"target windows",len(cases),"rows",doc["counts"])
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("base",type=Path);main(a.parse_args().base)
