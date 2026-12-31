"""Prospectively reserve paired source coverage, novel-camera controls, and transfer cases."""
from pathlib import Path
import hashlib,json
ROOT=Path("/media/raghav/HardDrive1/ActionTokenisation")
def stable(x):return int.from_bytes(hashlib.sha256(str(x).encode()).digest()[:8],"little")
def make():
    out=ROOT/"attention_arrival";out.mkdir(exist_ok=True)
    study=dict(question="Can later evidence update the remaining action slots, and can geometry predict when this is useful?",
        parent="Same goal-conditioned two_11 seed11 first-pass policy as primary. Actual learned fresh/stale readers are newly trained; all branch actions occur 4 controls after launch. The motor and every other query are frozen.",
        train="864 verified source demo windows, 132 held demonstration calibration windows. Train only a suffix-refinement pass with cached action hidden at launch, launch proposal, executed intervening four actions, actual current robot state and masked CLIP text. Arrived images: t,t+2,t+4; stale images: t-4,t-2,t. Full remaining six commands supervised. Fits with identical seeds 11,22,33, 600 AdamW steps, minibatch32, lr0.00025. Evaluate every150, select amplitude from 0,.25,.5,1 and checkpoint by macro-instruction validation arm MAE plus .15 jaw sign error. Zero output initially. Seed11 calibration governs physical deployment.",
        perturbation="For source fit/calibration, earn supervision from stock and perturbed prefixes on exactly the same layout, noise tape and tick. Disturbed setting either delays the executed command by four ticks for the eight controls immediately before the fork, or adds a signed .45 offset to one Cartesian axis (x or y) for eight controls, clipping that axis to [-1,1]. The policy sees actual previous applied commands. No future outcome used for enrollment. Perturbation independent of task phase and physical success. Record exact acquired camera, q, actions, proposals, simulator state. Held layout32 uses the preregistered neutral or +/- .15 x pulse over four controls; its weak pulse differs from stronger source shifts.",
        scopes="Original native primary remains intact. Fit/validation use only new adapters' 18 source instructions. Held pulse cases use 22 distinct instructions, not part of adapting the controllers or selectors. Foundation previously saw LIBERO. Source/validation expected labels may be sparse; retain all rows. All native branches on the same worker for each paired case.",
        forks={},arms=dict(fit=["carry","extra_pass","refresh","arrival"],validation=["carry","extra_pass","refresh","arrival"],test=["carry","extra_pass","refresh","arrival","stale"]),
        budget="This is a single-event causal experiment. Equal-count offline routing is distinguishable from fresh repeated live selection. Cached-only and fresh-arrival passes may cost different vision work; count new camera encoder calls and attention executions separately.",
        acquisition="Alternate three source data choices at the same registered group count: clean, shifted, hash-preassigned clean/shifted mixture. Fourth fit includes both at twice the source count. All interventions receive identical source/camera observations for the routing comparison. Hold endpoints private until frozen held choices. Report number of strictly matching, reached and discordant cases in every split.")
    for part,layouts in (("fit",(8,18,33,41)),("validation",(23,))):
        cases=[]
        for li,layout in enumerate(layouts):
            for task in range(6):
                for si,suite in enumerate(("spatial","object","goal")):
                    for band in range(2):
                        group=f"{suite}_t{task:02d}_i{layout:02d}_b{band}"
                        at=8*((3,8)[band]+stable(("cue",group))%3)+4
                        kind="lag" if (task+si+li+band)%2==0 else "drift"
                        for condition in ("clean","shift"):
                            cases.append(dict(id=group+"_"+condition,group=group,physical=group,exposure="source",task=task,suite=suite,layout=layout,band=band,fork=at,condition=condition,shift=kind if condition=="shift" else "none",sign=(-1,1)[stable(("sign",group))%2],axis=stable(("axis",group))%2,perturb=0))
        study["forks"][part]=cases
    held=json.loads((ROOT/"attention_motor/selector/disturbed/roster.json").read_text())
    study["forks"]["test"]=[dict(r,physical=r["group"],exposure="held",condition="native_pulse",shift="none",perturb=r["pulse"]) for r in held]
    path=out/"protocol.json";blob=json.dumps(study,sort_keys=True,indent=2)
    if path.exists() and path.read_text()!=blob:raise ValueError("Registered source protocol differs")
    path.write_text(blob);print({s:len(v) for s,v in study["forks"].items()})
if __name__=="__main__":make()
