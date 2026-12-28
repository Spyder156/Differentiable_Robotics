"""Freeze the same-task reference policy, matched intervention opportunities and native outcome comparisons."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np


def main(h):
    base=h/"overnight_physics/evidence";root=base/"recovery";(root/"refs").mkdir(exist_ok=True,parents=True)
    source=json.loads((h/"continuity_reference/protocol.json").read_text())
    phys=json.loads((base/"protocol.json").read_text());tapes={t["origin"]:t for t in phys["sources"]}
    records=[];meta={}
    for c in source["cases"]:
        task=c["suite"]+"_"+str(c["task"]);s=tapes[c["source"]]
        j=next(j for j,q in enumerate(s["targets"]) if q["object"]==c["target"])
        old=h/"continuity_reference/refs"/(task+".npz");new=root/"refs"/old.name
        # Export an explicit source-policy input whitelist. New-scene identities/poses/masks and predicates never enter the live reader.
        with np.load(old) as f:np.savez_compressed(new,**{k:f[k] for k in ("img","mask","q","action","grasp","lift","release","K","E")})
        meta[task]=dict(source_case=s["key"],target_idx=j,suite=c["suite"],task=c["task"],object=c["target"],instruction=c["instruction"],
                         heldout=task in phys["held_out_tasks"],ref_sha=hashlib.sha256(new.read_bytes()).hexdigest())
        splitmap={"test":[38,39,40,42]}
        if not meta[task]["heldout"]:splitmap["cal"]=[35,36]
        for split,starts in splitmap.items():
            for ini in starts:
                g=task+"_i"+str(ini);seed=int(hashlib.sha256(("outcome-recovery/"+g).encode()).hexdigest()[:8],16)
                for m in phys["modes"]:records.append(dict(id=g+"_"+m,group=g,task_name=task,init=ini,mode=m,seed=seed,split=split,
                        case=s["key"],target_idx=j,heldout=meta[task]["heldout"]))
    shutil.copyfile(Path(__file__).resolve().parents[2]/"paper/continuity_reference/matcher.py",root/"reference_matcher.py")
    doc=dict(tasks=meta,cal_inits=[35,36],test_inits=[38,39,40,42],n_cal=sum(v["split"]=="cal" for v in records),n_test=sum(v["split"]=="test" for v in records),
        shared_action="Repeat one same-task real successful demonstration for the nominal action path. All models and comparison clocks see the same original tape plus newly measured camera and state. Initializations are disjoint from the 3,590 recognition episodes. Five matched physical modes share the tape. The invisible temporary contact disturbance ends at the same absolute tick independent of controller choice.",
        opportunities={"early":"source close + 3 controls","decision":"source held lift + 6 controls","late":"source held lift + 18 controls"},
        native_branches=["carry","early","decision","late"],
        recovery="At trigger, open and retract for 8 controls, locate the source-annotated object by RGB patch registration, approach the shifted reference wrist pose for 24 controls, then replay the reference remainder with actual proprioceptive feedback. The single reference silhouette and its grasp/lift annotation are provided on source only. No test target poses, contact/predicate labels, perturbation IDs, or true success are available for decision or correction. One recovery maximum.",
        analysis="Before opening fresh outcomes, seal each trained reader's carry/retry choice at the common decision using source-only thresholds, source-calibrated equal expected call rates, and deterministic call-count-matched pseudorandom allocation. Run every physical branch under verified identical reset and common action input. Separately execute a sample of chosen policies with an actual online sensor-to-action scorer. Report achieved solves, placements, post-decision held target, and the benefit/harm of intervening. Recovery is a physically executed reference-conditioned controller, not a language-only skill.",
        utility="Fit a separate ridge utility estimate on complete calibration carry/retry branches conditional on deployable reader output and robot/finger state. Six calibration task names; three held-out test instructions receive no native utility fitting. No test outcomes or test-label tuning.")
    (root/"protocol.json").write_text(json.dumps(doc,indent=2)+"\n");(root/"manifest.jsonl").write_text("".join(json.dumps(v)+"\n" for v in records))
    print(doc["n_cal"],doc["n_test"],len(meta))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("hdd",type=Path);main(p.parse_args().hdd)
