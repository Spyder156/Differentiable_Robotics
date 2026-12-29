"""Register conditional capacity for an independent, same-actuator timing study."""
import hashlib
import json
from pathlib import Path

from drive import LOCAL,NATIVE,json_file
from prepare import digest


def register():
    primary=json.loads((NATIVE/"protocol.json").read_text())
    source={r["task_name"]:r for r in primary["rows"]if r["split"]=="source"}
    all_tasks={r["task_name"]:r for r in primary["rows"]if r["split"]=="test"}
    option=json.loads((NATIVE/"intent/protocol.json").read_text())
    excluded=set(primary["excluded"]+primary["layouts"]["source"]+primary["layouts"]["test"]+option["calibration_layouts"])
    def key(s):return hashlib.sha256(s.encode()).hexdigest()
    ranks=sorted(set(range(50))-excluded,key=lambda i:key(f"same-corrected-actuator-recorded-reward-v1/{i}"))
    rows=[]
    for split,layouts,tasks in (("calibration",ranks[:2],source),("test",ranks[2:3],all_tasks)):
        for init in layouts:
            for mode in ("nominal","offset_near","offset_far","slick","slip"):
                for name,t in sorted(tasks.items()):
                    rows.append(dict(t,id=f"{name}_i{init:02d}_{mode}",split=split,init=init,mode=mode,
                        seed=int(key(f"native-recovery-seed/{name}/{init}")[:8],16)))
    assert len(rows)==105 and len({r["id"]for r in rows})==105
    spec=dict(parent=digest(NATIVE/"protocol.json"),corrected_actor=digest(LOCAL/"models/corrected_11.pt"),
        registered_camera_input="Same source motor body as used for the issued proposals: original frozen v1c camera and actual corrected ACT mixer in nine successively emitted tokens.",
        calibration_layouts=ranks[:2],test_layouts=ranks[2:3],excluded=sorted(excluded),rows=rows,
        actions=["fixed","always_early","always_late"],budget="One extra mid-queue query at most. Repeat the parent's fixed 10-control execution, candidate schedule and phase fallback.",
        fit="Frozen corrected seed11 for all three branches, never updated from fresh targets. Sixty independent calibration triplets from six instructions. Signed, direct, age and plan-blind three-seed clocks; same 300 updates, source-scaled Gaussian-free normalization, training hazards and strict positive cut as the original ACT-utility study. Equal maximum call budget. Also report source-duration random control and call counts, plus random expectation conditioned on task/mode where supported.",
        test="Forty-five fresh physical triplets, nine instructions times five conditions on one held-out layout; disclose absence of within-task/mode layout variation. Compare task completion and realized calls, cluster by nine tasks, repeat across three novel-to-the-clock identities. Offline choice among measured terminal futures, verify identical upstream histories. No test terminal labels to the fitter, journal weights/decisions before scoring. Primary prior 90 evaluations are separate.",
        capacity="Run only with explicit simulator lane clearance, without delaying the primary. If capacity runs out report exact collected coverage; no replacement of incomplete or low-performing cases.")
    r=LOCAL/"same_actuator";r.mkdir(exist_ok=True)
    path=r/"protocol.json"
    if path.exists():assert json.loads(path.read_text())==spec
    else:json_file(path,spec)
    print("same actuator",ranks[:3],digest(path))


if __name__=="__main__":register()
