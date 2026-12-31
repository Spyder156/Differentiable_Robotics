"""Pre-outcome registration of a counterbalanced moderate actuator deviation."""
import hashlib
from protocol import OUT, sha, save

def register(root=OUT):
    cases=[]
    for suite,tasks in (("spatial",range(6,10)),("object",range(6,10)),("goal",range(6,10)),("10",range(10))):
        for task in tasks:
            key=f"{suite}_t{task:02d}_i32"
            order=int.from_bytes(hashlib.sha256(("attention-independent-drift/"+key).encode()).digest()[:4],"big")
            cases.append(dict(task=task,suite=suite,layout=32,group=key,order=order))
    for j,c in enumerate(sorted(cases,key=lambda r:r["order"])):
        c["band"]=j%2
        c["fork"]=(20 if c["band"]==0 else 68)+8*(c["order"]%3)
    rows=[dict(**c,id=c["group"]+"_"+name,pulse=sign) for c in cases for name,sign in (("minus",-1),("neutral",0),("plus",1))]
    dest=root/"disturbed";save(dest/"roster.json",rows,True)
    save(dest/"protocol.json",dict(goal="Does the same frozen selector recognize when additional computation helps after unexpected physical drift?",
        registry=sha(dest/"roster.json"),base=sha(root/"protocol.json"),optional="Run only after mandatory original native comparisons and live matched-budget deployment.",
        tasks="22 original held instructions; fresh native layout 32. Each physical center spans zero, negative, positive external x deviation and all three native motor futures.",
        intervention="After assembling each native actuator command, add pulse sign times 0.15 to X at four ticks immediately preceding the registered fork. Clip only X to [-1,1]. Record nominal and actual commands, measured hand displacement at the fork, exact independent reset/branch prefixes. Thirty mm is nominal maximum requested drift, actual drift is measured separately.",
        choices="No weight, threshold, budget, fitting, roster, or per-case settings depend on these target rewards. Commit all original source-fitted readout choices on fresh measured observations before release. Nominal and disturbed rows use the same decision clock, task, source instruction and base motor/noise convention.",
        endpoints="Complete sign-matched group counts; separate neutral, displacement signs, short and long, attained XYZ displacement, change in prevalence of a rescue/harm and frozen 50% signed-vs-direct choices. No model receives pulse identity. Count early terminations and prefix mismatches. Report if capacity prevents full collection."),True)
    return rows

if __name__=="__main__":register()
