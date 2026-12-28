"""Register a physical material-correspondence dataset before collecting its test scenes."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from streams import digest,write


def register(root):
    spec=json.loads((root/"core/previous_split.json").read_text())
    base=root/"source/compact";d=json.loads((base/"design.json").read_text())
    tasks={k:int(v) for k,v in spec["exact_task_map"].items()};enrolled=set(spec["source_ids"])
    src={i:[] for i in range(40)}
    for rows in d["splits"].values():
        for e in rows:src[e["task"]].append(e)
    for v in src.values():v.sort(key=lambda e:e["id"])
    known=json.loads((root/"contact_tapes/protocol.json").read_text())["sources"];rows=[];rand=np.random.default_rng(728004)
    def put(suite,n,init,part,tape,actions,origin):
        name=f"{part}_{suite}{n:02}_i{init:02}_{len(rows):03}"
        transitions=np.flatnonzero((actions[1:,-1]>=0)!=(actions[:-1,-1]>=0))+1
        until=min(len(actions)-1,260)
        if until<32:return
        uniform=np.unique(np.linspace(8,until-8,10).astype(int));centers=list(uniform)
        for k in transitions[(transitions>=11)&(transitions<until-12)][:4]:
            centers.extend([int(k)-3,int(k),int(k)+4,int(k)+8])
        centers=sorted({j for j in centers if j>=4 and j+8<=until})
        rows.append(dict(key=name,suite=suite,task=int(n),init=int(init),part=part,tape=tape,origin=origin,source_sha=digest(root/tape),
                         sample_reference=list(map(int,centers)),length=until,task_group=f"{suite}/{n}"))
    for key,i in sorted(tasks.items()):
        suite,num=key.split("/");n=int(num);train=i in enrolled
        for j,init in enumerate((2,12,26,38)):
            entry=src[i][int(rand.integers(len(src[i])))];rel="source/compact/episodes/"+entry["file"]
            with np.load(root/rel) as f:a=f["a"]
            put(suite,n,init,"train" if train else "calibration",rel,a,"source-task ordinary demonstration on a new native state")
        if train:
            entry=src[i][int(rand.integers(len(src[i])))];rel="source/compact/episodes/"+entry["file"]
            with np.load(root/rel) as f:a=f["a"]
            put(suite,n,44,"newlayout",rel,a,"retained instruction, disjoint physical initialization")
    # These new task-suite cases never enter visual weights. Source-only donor is an instrument for producing movement.
    sourcefiles=[r for i in enrolled for r in src[i]]
    for n in range(10):
        for init in (2,12,26,38):
            entry=sourcefiles[int(rand.integers(len(sourcefiles)))];rel="source/compact/episodes/"+entry["file"]
            with np.load(root/rel) as f:a=f["a"]
            put("10",n,init,"newtask",rel,a,"source demonstration generating movement on excluded instruction")
    for k in sorted(known,key=lambda a:a["key"]):
        suite=k["suite"];n=int(k["task"]);i=tasks.get(f"{suite}/{n}",-1)
        rel="contact_tapes/"+k["key"]+".npz"
        with np.load(root/rel) as f:a=f["action"]
        for init in (int(k["source_init"]),(int(k["source_init"])+17)%50):
            tag="train" if i in enrolled else "newtask" if suite=="10" else "calibration"
            put(suite,n,init,tag,rel,a,"recorded successful tape on native source initialization" if init==k["source_init"] else "same tape under new object layout")
    result=dict(rows=rows,horizons=[1,2,4,8],camera="agentview native 224; infer from RGB and strictly past controls only",source_task_ids=sorted(enrolled),
        measured="Source pixel samples are unprojected from actual depth, bound to visible MuJoCo geometry bodies, carried with the measured rigid transform, and projected into the target camera. Backward and forward coordinate fields and occlusion checks are diagnostic/training targets only. A tiny native camera translation at identical robot state is a separate nuisance intervention. Report robot to movable object finger contact and simulator grasp flags distinctly; human phase labels and future motions never enter the frame encoder.",
        split="24 source / six whole held source instructions / ten entirely withheld LIBERO-10. Separate unseen layout panel on source instructions. Earlier compact visual and control studies are separately locked. Successful-tape source files may have older exposures; new material targets and results were not available when this program was registered.",
        quality="Verify identity reprojection, actual held-out RGB photometric warp of visible material versus identity, known camera-only flow at identical qpos/qvel, optical-vs-physical separation, moving/static coverage, and counts of positive/negative actual contacts. Report quality failures and missing captures without replacing cases.",
        learn="Compare final v1c block trained with source visual/action losses at fixed patch addresses vs matched learnable action/time spatial transport vs measured native rigid transport supervision. Maintain original semantic teacher, source-duration conditioning and ordinary-action readout. Expose global and local token statistics and continuous motion vs sharp visible contact evidence; reserve the postfreeze contact assay collected by the evidence team for independent transfer.")
    out=root/"results/material";out.mkdir(exist_ok=True,parents=True);p=out/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==result
    else:write(p,result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);register(p.parse_args().root)
