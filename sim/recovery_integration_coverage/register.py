"""Register an equal-data test of recovery teaching coverage on new robot starts."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(s):return hashlib.sha256(s.encode()).hexdigest()

def main(root):
    folder=root/"coverage";folder.mkdir(exist_ok=True)
    primary=read(root/"native/protocol.json");align=read(root/"alignment/protocol.json")
    templates={r["task_name"]:r for r in primary["rows"] if r["split"]=="test"}
    old=read(root/"native/intent/source_teaching.json")
    supported=sorted({r["id"].rsplit("_i",1)[0] for r in old});assert len(supported)==4
    missing=sorted(set(align["source_tasks"])-set(supported));assert missing==["10_2","spatial_8"]
    groups={t:[] for t in align["source_tasks"]};seen={}
    for r in align["train"]:
        p=root/"alignment/train"/(r["id"]+"_annotated.npz")
        with np.load(p) as z:
            if not bool(z["success"]):continue
        groups[r["task_name"]].append(r["id"]);seen[r["id"]]=r
    for task,ids in groups.items():ids.sort(key=lambda i:key("coverage-v1/"+i))
    old_only=sum((groups[t][:9] for t in supported),[])
    expanded=groups["10_2"][:12]+groups["spatial_8"][:2]+sum((groups[t][:n] for t,n in zip(supported,[6,6,5,5])),[])
    assert len(old_only)==len(expanded)==36 and len(set(old_only+expanded))==50
    sources=[]
    for rid in sorted(set(old_only+expanded)):
        r=seen[rid];src=root/"alignment/train"/(rid+"_annotated.npz")
        native=dict(templates[r["task_name"]],id=rid,split="source",mode=r["mode"],init=r["init"],seed=r["seed"])
        sources.append(dict(row=native,archived=sha(src)))
    target=[]
    used=set(primary["excluded"]+primary["layouts"]["source"]+primary["layouts"]["test"]+[r["init"] for r in align["train"]+align["test"]]+[22,46,49])
    assert not {3,44}&used
    for layout in (3,44):
        for mode in ("nominal","offset_far","slip"):
            for task,r in sorted(templates.items()):
                seed=int(key(f"coverage-heldout/{task}/{layout}")[:8],16)
                target.append(dict(r,init=layout,mode=mode,id=f"{task}_i{layout:02}_{mode}",split="test",seed=seed))
    spec=dict(sources=sources,target=target,supported=supported,additional=missing,old_only=old_only,expanded=expanded,
        old_teaching=sha(root/"native/intent/source_teaching.json"),source_archive=sha(root/"alignment/protocol.json"),
        design="Original 55 successful corrective trajectories cover four instructions. Two new models both receive another 36 physically successful demonstrations, from the same source-reference controller, learned with the same seed, 2600 updates, minibatch and loss. For one model all 36 reinforce four already supervised instructions. For the other 22 reinforce those four, 12 teach task 10_2 and two teach spatial_8. The two rosters intentionally share 22 new episodes. This tests breadth of teaching at fixed number of trajectories; the newly taught demonstrations have different trajectories and lengths.",
        source="Select archival successes on the ten source alignment layouts only, deterministic hash rank within each instruction. Reproduce all fifty unique native source trajectories, check simulator/robot/visual and full terminal completion, re-encode their observations through the unmodified INERTIA camera. Existing base model, normalization and ACT action decoder stay fixed. No extra object labels enter the trained policy.",
        test="Nine instructions, two previously unused layouts for these comparisons (3 and 44), three conditions. Four measured native arms on each: ordinary ACT, original 55-example learned option, plus36 supported-only, plus36 expanded-coverage. Identical late opportunity, measured state, one learned mode active until terminal, continuously replanned in all three options. Report whole goals and held lifts separately in previously supervised four, newly supervised two, three withheld instructions, and all. This is a behavior-learning comparison with fixed entry; timing is isolated elsewhere.",
        claim="The prospective test of improved coverage is expanded vs both the original and equal-count supported-only training on the two newly covered instructions. Report impacts on all tasks and previously supported cases, even when expanded loses. Single training seed per actuator and only two unique positives on spatial_8.")
    p=folder/"protocol.json"
    if p.exists():
        original=read(p)
        if "drawer task 10_2" in original["design"]:
            original["design"]=original["design"].replace("drawer task 10_2","task 10_2")
            (folder/"caption_correction.json").write_text(json.dumps(dict(protocol=sha(p),caption="Task 10_2 is the pot-and-stove instruction. Task identities, enrollment and outcomes are unchanged."),indent=2)+"\n")
        assert original==spec
    else:p.write_text(json.dumps(spec,indent=2)+"\n")
    print(sha(p),len(sources),len(target),supported,missing)
if __name__=="__main__":main(Path(sys.argv[1]))
