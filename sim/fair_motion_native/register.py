"""Register policy, donor and physical layout assignments before native evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

SUITES = ("spatial", "object", "goal", "10")
TASKS = (0,4,2,6,8,1,3,5,7,9)
LAYOUTS = (18,34)
SEEDS = (11,22,33)
PERTURB_TASKS = {"spatial":(0,4),"object":(0,4),"goal":(1,4)}
REGIMES = ("trainable",)
MODES = ("conventional","fixed","direct","turn")

def cases(init_ids, tasks, disturbances=False):
    found=[]
    for t in tasks:
        for suite in SUITES:
            if disturbances and t not in PERTURB_TASKS.get(suite,()):continue
            for i,init in enumerate(init_ids):
                for sign in ((-1,1) if disturbances else (0,)):
                    src=f"{suite}_t{t:02d}"
                    label={0:"nominal",-1:"yneg",1:"ypos"}[sign]
                    found.append(dict(id=f"{src}_i{init:02d}_{label}",suite=suite,task=t,init=init,
                        dy=.03*sign,disturbance=label,donor=f"{src}_i{init_ids[1-i]:02d}_{label}",
                        exposure="withheld_long" if suite=="10" else "familiar"))
    return found

def spec():
    return dict(
      pilot=dict(cases=cases((8,41),(0,4)),seeds=[11],models=["reward_fixed_turn","reward_fixed_direct"],
          schedules=["live","donor","at6","at10"],purpose="Previously fitted two-camera source-return heads on a common action motor; source chopper has exactly two launches per complete 20 actions. Fixed 6/10 shared across readouts because motor is byte identical. Layouts 8/41 are new to this actor comparison but can have historical LIBERO exposure."),
      final=dict(cases=cases(LAYOUTS,TASKS),seeds=SEEDS,models=MODES,
          schedules={"conventional":["live"],"fixed":["live"],"direct":["live","donor","at10"],
                     "turn":["live","donor","at10","rotated"]},
          primary="Seed11 all 40 subjects and both scene starts for every comparison. Independently fitted seeds22 then33 replicate in fixed order. All modes see the same synchronized dual camera observations, gripper, executed commands and instruction; both adaptive models have the same motor and clock capacity within the new model family. The shared-checkpoint live/donor comparison intervenes on timing only. Total active decoder queries and paid queries per 100 steps measured on every case.",
          donor="Reciprocal exchange of complete temporal intervals recorded on the other prespecified layout of the same instruction, physical perturbation direction, training seed and checkpoint. First command t=0 is always a paid query. Repeat the observed completed interval sequence cyclically when the donor terminates first. Never reuse donor frames/actions/embeddings. Shorter terminal tails excluded from interval construction; report donor length and extrapolation. Donor is an offline diagnostic, not a deployable clairvoyant expert.",
          rotated="Own completed duration sequence, cyclically moved by halfway through its length (at least one) before replay; preserve full-cycle calls/control exactly. Schedule-only oracle for the same original start. The own tape is solely used for this explicit offline duration-histogram control. Real native returns.",
          fairness="Free native clocks use only elapsed age since last real query; 3..20 controls, initial query at 0, no forced periodic reset. Calibrate each threshold on source validation for interval10 and disclose target drift; chronological paired at-risk ticks and before either arm terminates overlap. Fixed streams emit at ten. In finite terminated episodes rates may differ; report raw calls and common-time counts. Separately trace exact phase-shuffle and rate-standardized reward analyses rather than claiming a fixed per-episode quota.",
          coverage="Fresh to these newly fitted policies, not new simulators. Both start IDs have appeared in other historical projects. No target endpoint will tune a model or threshold. All arms, seeds and timing rules must be immutable from source before inspecting final outcomes."),
      stress=dict(cases=cases(LAYOUTS,TASKS,True),seeds=SEEDS,models=["conventional","fixed","direct","turn"],
          schedules={"conventional":["live"],"fixed":["live"],"direct":["live","donor"],"turn":["live","donor","at10"]},
          timing="Immediately after each policy commits control22 and before the native step producing observation23, translate the named free object by exactly ±30 mm world y, retaining orientation/velocity; no shift labels, ground-truth object id, physics state or goal flags reach any policy. Match each perturbed prefix to its own nominal trajectory. Six source-suite manipulations with one named object; all two layouts and directions are kept. All 3 seeds if throughput permits, with seed11 first."),
      split=dict(native_train=[17,36],native_validation=[7],historical_development=[8,41],final=[18,34]),
      environment=dict(horizons={"spatial":220,"object":280,"goal":300,"10":520},hz=20,cam=[256,256],
          pose="Native official init states. For every arm reconstruct environment under Python, NumPy and environment seed0. Ten settling no-ops with open jaw. Rotate exterior and eye-in-hand by 180 degrees once. Command XYZ plus axis-angle are clipped to ±1, jaw uses native −1=open, +1=close."),
      endpoints="Official final native clauses. Acquisitions use true bilateral native grasp + height gain >25 mm for a named target. Paired cluster uncertainty resamples task identities; preserve both starts and all matched seeds. Mark actual physical eligibility, sensor equality and actuator histories through the first distinct elected time. All terminal failures count.")
def write(path,data):
    b=(json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
    if path.exists():assert path.read_bytes()==b,path
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
    return hashlib.sha256(b).hexdigest()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dest",type=Path)
    print(write(p.parse_args().dest,spec()))
