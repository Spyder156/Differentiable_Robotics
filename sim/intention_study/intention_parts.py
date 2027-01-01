"""Separate the issued-program and feedback changes caused by the registered old-code swap."""
import json
from pathlib import Path
import numpy as np
import torch
from model import IntentMotor


@torch.inference_mode()
def analyze(root):
    parent=root/"models/intention_11_5400.pt"
    model=IntentMotor.load(parent,device="cpu")
    rows=[]
    traces=sorted((root/"native/trials/intention_11_5400_fixed").glob("*.npz"))
    if len(traces)!=80:
        raise ValueError(f"Expected the complete fixed-intention cohort; found {len(traces)}")
    for f in traces:
        with np.load(f,allow_pickle=False) as trial:
            steps=len(trial["a"])
            for tick in (15,75):
                if tick>=steps:continue
                starts=trial["launch"]
                k=int(np.searchsorted(starts,tick,side="right"))-1
                age=int(trial["age"][tick])
                assert age==5 and starts[k-1]==tick-15
                current,old=(torch.from_numpy(trial["tokens"][i]) for i in (k,k-1))
                observed=torch.from_numpy(trial["observed"][tick])
                phase=torch.tensor(age)
                current_plan,old_plan=(model.proposal_from_token(z)[age] for z in (current,old))
                def feedback(code):
                    return model.correction(code,observed,phase)-model.correction(code,code,phase)
                current_feedback,old_feedback=feedback(current),feedback(old)
                current_y=current_plan+current_feedback
                current_action=model.native(current_y)
                np.testing.assert_allclose(current_action.numpy(),trial["a"][tick],atol=4e-5,rtol=3e-5)
                changed={
                    "replace_program":old_plan+current_feedback,
                    "replace_feedback_code":current_plan+old_feedback,
                    "replace_both":old_plan+old_feedback,
                }
                row=dict(case=f.stem,task=f.stem.rsplit("_",1)[0],tick=tick)
                for name,y in changed.items():
                    delta=model.native(y)-current_action
                    row[name]=dict(arm_mae=float(delta[:6].abs().mean()),jaw_flipped=bool(delta[-1]),actions=delta.tolist())
                # The two substitutions add exactly in pre-clipping, pre-threshold action space.
                torch.testing.assert_close(changed["replace_program"]+changed["replace_feedback_code"]-current_y,changed["replace_both"])
                rows.append(row)
    results={}
    for tick in (15,75):
        cohort=[r for r in rows if r["tick"]==tick]
        results[str(tick)]={"reached":len(cohort),"enrolled":80}
        for name in ("replace_program","replace_feedback_code","replace_both"):
            bytask={}
            for r in cohort:bytask.setdefault(r["task"],[]).append(r[name]["arm_mae"])
            results[str(tick)][name]=dict(task_macro_arm_mae=float(np.mean([np.mean(v) for v in bytask.values()])),
                                           jaw_flips=sum(r[name]["jaw_flipped"] for r in cohort))
    output=root/"intention_parts.json"
    tmp=output.with_suffix(".part")
    tmp.write_text(json.dumps(dict(summary=results,rows=rows,description="Single-command effects at matched states. The separated components were not deployed in these trials."),indent=2))
    tmp.replace(output)


if __name__=="__main__":
    torch.set_num_threads(1)
    analyze(Path("/workspace/intention_study"))
