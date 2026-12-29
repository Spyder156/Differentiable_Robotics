"""Lock exogenous mid-queue object motion without consulting future outcomes."""
import argparse,json,hashlib
from pathlib import Path

def main(path):
    cases=[]
    tasks={"spatial":[0,4],"object":[0,4],"goal":[1,4]}
    for taskpos in range(2):
        for suite,ids in tasks.items():
            for sign in (-1,1):
                t=ids[taskpos];base=f"{suite}_t{t:02d}_i12"
                cases.append(dict(id=base+("_neg" if sign<0 else "_pos"),nominal=base,suite=suite,task=t,init=12,
                                  exposure="familiar",dy=sign*.03))
    p=dict(cases=cases,modes=["mature_fixed_11","mature_direct_11","mature_turn_11"],
           opportunity="All policies execute the actual decoded command at tick22. Immediately before the native transition producing observation 23, the benchmark shifts only the named free target object's world-y coordinate by +0.030 or −0.030 metres, preserving all quaternion and other position coordinates and velocities. The simulator steps normally and returns the real two camera images. The motor and clock have no target ID, position, perturbation flag or distribution label. No new proposal at 23 unless its original fixed/learned schedule would launch (by quota it cannot plan again until phase5).",
           matching="Compare all 36 native trajectories on exactly the same six (task,official initial state12) as the already recorded nominal mature actors. Both signs, all three actors. Preserve every initial fingerprint, pre-perturbation camera/q/command hashes, actual grasp/contact at perturbation, full commanded and physically measured displacement and every task endpoint.",
           task_rule="Use official indices0 and4 in each source suite. An item must be a free named object that can actually be shifted, so replace goal task0 (open anchored drawer) with the first subsequent official index with one named free target, goal1. Selection uses BDDL definitions and no disturbance scores. The nominal ceiling had already been measured when this follow-up was proposed.",
           endpoint="Native terminal goal. Named target lifted >25 mm, first second-query phase after the shift and pre/post command difference are secondary. Same two paid queries per 20 controls. Analyze whole tasks as paired clusters, both signs retained.")
    text=json.dumps(p,indent=2)+"\n";path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_text()==text
    path.write_text(text);print(hashlib.sha256(text.encode()).hexdigest())

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dest",type=Path);main(p.parse_args().dest)
