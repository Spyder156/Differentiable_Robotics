"""Register complementary long-instruction exposure and native tests before fitting."""
import hashlib
import json
from pathlib import Path

SEEDS=[11,22,33]
FOLDS=("even","odd")
ARMS=("stock","fixed","direct","turn")
BASE=Path("/workspace/overnight_actor")


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while b:=f.read(2**20):h.update(b)
    return h.hexdigest()


def seal(p,d):
    text=json.dumps(d,sort_keys=True,indent=2)+"\n"
    if p.exists():assert json.loads(p.read_text())==json.loads(text),p
    else:
        tmp=p.with_suffix(".part");tmp.write_text(text);tmp.replace(p)


def ordered(rows):
    return sorted(rows,key=lambda r:hashlib.sha256(("long-geometry-source/"+r["file"]).encode()).digest())


def register(root):
    original=BASE/"data/multichunk/cache/manifest.json"
    raw=json.loads(original.read_text())["splits"]
    assert len(raw["unseen"])==379 and len(raw["train"])==1183 and len(raw["validation"])==131
    cases=[dict(suite="10",task=t,init=i) for t in range(10) for i in (5,29)]
    cases += [dict(suite=s,task=1,init=29) for s in ("spatial","object","goal")]
    replay=[];familiar_val=[]
    for t in range(10,40):
        replay.extend(ordered([r for r in raw["train"] if r["task"]==t])[:5])
        familiar_val.extend(ordered([r for r in raw["validation"] if r["task"]==t])[:2])
    assert len(replay)==150
    code={f"{folder}/{f.name}":sha(f) for folder in ("code","joint","actor") for f in sorted((root/folder).glob("*.py")) if folder!="code" or f.name in ("long_design.py","long_fit.py","long_native.py")}
    design=dict(cases=cases,seeds=SEEDS,folds=list(FOLDS),expected=759,source=sha(original),code=code,
        intuition="A policy trained on simple tasks alone seldom completes a new compositional task, limiting the power to compare timing. Add genuine long demonstrations, then compare matched clocks at fixed motor competence.",
        allocation="Two complementary folds expose the common pretrained motor to five of ten LIBERO-10 dataset instruction IDs. Each instruction is assessed both after exposure and with every demonstration of that instruction withheld. Physical suite task order is mapped by its emitted task_index, not by position in the simulator list.",
        warm="Each fold and seed starts from its own released local 18000-update familiar-task bidirectional ACT. Train 8000 additional updates on half long and half familiar replay windows. Select at 2000,4000,6000,8000 by equal weight of familiar and long source-validation action L1. The pretrained feature scale is retained.",
        timing="Keep the warm motor as the stock fixed-ten baseline. The fixed, direct and geometric variants then receive the same 3000-update ordered execution adaptation and ACT supervision as the previous strong cohort. The shuffled-duration condition deploys exactly the geometric weights. No new cross-episode labels or task-specific events supervise a boundary.",
        primary="Within each exposure category compare full native task completion, geometry versus direct and geometry versus the same motor drawing source-matched durations. Also report fixed adaptation, stock and original unexposed stock. Individual-task, seed, physical start and call counts stay visible. The three familiar probes assess gross forgetting.",
        exposure="Two native layout IDs were designated for this study before any new policy ran. Other lab policies may have seen the same standard benchmark layouts. The goal specifies long-instruction exposure, not novel physics or a proprietary benchmark.")
    out=root/"protocol.json"
    if not out.exists():assert not list(root.glob("*/strong_native/*/*.npz"))
    seal(out,design)
    for name in ("reference",*FOLDS):
        p=root/name
        for n in ("data/multichunk/cache","data/encoder_v1c","strong_source","strong_models","strong_native","locks","logs"):
            (p/n).mkdir(exist_ok=True,parents=True)
        for dest,target in ((p/"inputs",BASE/"inputs"),(p/"data/encoder_v1c/features_all",BASE/"data/encoder_v1c/features_all")):
            if not dest.exists():dest.symlink_to(target,target_is_directory=True)
        exposed=[] if name=="reference" else [t for t in range(10) if t%2==int(name=="odd")]
        long_train=[];long_val=[]
        for t in exposed:
            eps=ordered([r for r in raw["unseen"] if r["task"]==t]);long_val.extend(eps[:5]);long_train.extend(eps[5:])
        dataset=dict(splits=dict(train=replay+long_train,validation=familiar_val+long_val,unseen=[]))
        assert not {r["id"] for r in dataset["splits"]["train"]}&{r["id"] for r in dataset["splits"]["validation"]}
        manifest=p/"data/multichunk/cache/manifest.json";seal(manifest,dataset)
        spec=dict(protocol=sha(out),cases=cases,rules=list(ARMS) if name!="reference" else ["stock"],seeds=SEEDS,
            history=12,horizon=20,steps=3000,batch=10,checks=[750,1500,2250,3000],fold=name,exposed_task_ids=exposed,
            long_train_episodes=len(long_train),long_validation_episodes=len(long_val),familiar_train_episodes=len(replay),
            familiar_validation_episodes=len(familiar_val),split_hash=sha(manifest))
        seal(p/"strong_protocol.json",spec)
    return design

