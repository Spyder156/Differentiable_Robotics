"""Locate discordant native goals in matched rollouts with measured named-object acquisition."""
import json
from pathlib import Path
import sys


def write_report(root):
    comparisons=[("Original INERTIA versus released DINO","actor/contrast/rows.json","raw","v1c"),
                 ("Temporal versus matched spatial camera","encoder_ablation/motor_rows.json","static","ordered")]
    for cam in ("ordered","static"):
        if (root/f"dualview/{cam}/verified.json").exists():
            comparisons.append((f"Real wrist versus exterior repeat, {cam}",f"dualview/{cam}/outputs/{cam}/rows.json","repeat","dual"))
    result={}
    for name,source,first,second in comparisons:
        if not (root/source).is_file():continue
        rows=json.loads((root/source).read_text())
        cases={}
        for row in rows:
            if row["kind"] in (first,second) and row["exposure"]=="familiar":
                key=tuple(row[k] for k in ("suite","task","init","seed"))
                pair=cases.setdefault(key,{})
                assert row["kind"] not in pair
                pair[row["kind"]]=row
        if len(cases)!=180 or not all(len(pair)==2 for pair in cases.values()):continue
        stages={}
        for a in ("fixture","both held","first only held","second only held","neither held"):
            stages[a]=dict(pairs=0,first_only_goal=0,second_only_goal=0,both_goal=0,neither_goal=0)
        for pair in cases.values():
            a,b=pair[first],pair[second]
            assert a["has_subject"]==b["has_subject"]
            if not a["has_subject"]:stage="fixture"
            elif a["lift"] and b["lift"]:stage="both held"
            elif a["lift"]:stage="first only held"
            elif b["lift"]:stage="second only held"
            else:stage="neither held"
            category={(False,False):"neither_goal",(False,True):"second_only_goal",(True,False):"first_only_goal",(True,True):"both_goal"}
            stages[stage]["pairs"]+=1
            stages[stage][category[a["success"],b["success"]]]+=1
        result[name]=dict(comparator=first,treatment=second,stages=stages,paired_starts=len(cases),
            shared_reset_fingerprints=sum(pair[first]["start"]==pair[second]["start"] for pair in cases.values()))
    out=root/"acquisition_stages.json"
    tmp=out.with_suffix(".part");tmp.write_text(json.dumps(result,indent=2));tmp.replace(out)
    return result


if __name__=="__main__":write_report(Path(sys.argv[1]))
