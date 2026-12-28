"""Freeze contact-law candidates and untouched simulator starts independently of their outcomes."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, value):
    if path.exists():
        assert path.read_text() == value, path
    else:
        temp = path.with_suffix(".part"); temp.write_text(value); temp.replace(path)


def main(root):
    g = root/"gentle"; g.mkdir(exist_ok=True)
    primary = json.loads((root/"protocol.json").read_text())
    phases = {}
    for r in sorted(primary["sources"], key=lambda r: (r["suite"], r["task"], r["source_init"])):
        task = f'{r["suite"]}_{r["task"]}'
        ac = np.load(root/"sources"/(r["key"]+".npz"))["action"]
        for j, c in enumerate(r["targets"]):
            key = (task,c["object"])
            if key in phases: continue
            onset = c["up"] + 3
            opened = np.flatnonzero(ac[onset:,6] <= 0)
            first_open = onset + int(opened[0]) if len(opened) else len(ac)
            retention = int(min(c["up"]+18, first_open, len(ac)))
            phases[key] = dict(task_name=task, case=r["key"], target_idx=j, target=c["object"],
                               source_init=r["source_init"], retention_tick=retention, retention_onset=onset,
                               opportunity=bool(retention>=onset+5), **{k:c[k] for k in ("close","grasp","up","decision")})
    held = primary["held_out_tasks"]; source=[]; prospective=[]
    A = {f"grip_{i}":dict(family="grip",mu=mu,down=0.,lateral=0.) for i,mu in enumerate((.55,.22,.09,.035))}
    B = {f"retention_{i}":dict(family="retention",mu=mu,down=down,lateral=lat) for i,(mu,down,lat) in enumerate(zip((.4,.22,.09,.035),(2.45,4.90,7.35,9.81),(0.,0.,.8,1.6)))}
    modes={"nominal":dict(family="nominal"),"sham":dict(family="sham"),**A,**B}
    fresh=[34,37,44,46,47,48,49]
    for p in phases.values():
        for calibration,inits in ((True,[0,6,12,p["source_init"]]),(False,fresh)):
            if calibration and p["task_name"] in held: continue
            for i in inits:
                group=f'g_{p["case"]}_{p["target_idx"]}_i{i:02d}'
                for m in (modes if calibration else ("nominal","sham","grip_selected","retention_selected")):
                    row=dict(**p,group=group,init=i,seed=int(hashlib.sha256(group.encode()).hexdigest()[:8],16),
                             id=group+"_"+m,mode=m,split="source" if calibration else "newtask" if p["task_name"] in held else "newlayout")
                    (source if calibration else prospective).append(row)
    assert (len(phases),len(source),len(prospective))==(21,640,588)
    assert set(fresh).isdisjoint({r["init"] for r in source})
    for name,rows in (("calibration.jsonl",source),("manifest.jsonl",prospective)):
        write(g/name,"".join(json.dumps(x,sort_keys=True)+"\n" for x in rows))
    p=dict(base_roster_sha256=sha(root/"manifest.jsonl"),sources_sha256=sha(root/"protocol.json"),
           calibration_sha256=sha(g/"calibration.jsonl"),prospective_sha256=sha(g/"manifest.jsonl"),
           n_source=len(source),n_test=len(prospective),phases=list(phases.values()),configs=modes,
           membership="First original verified tape by native source init per distinct (instruction, named target). Calibration uses only 16 familiar phases and four physically constructed starts each. Test uses all 21 phases and seven new native starts each. Physical controls and text, references and thresholds remain fixed. No new model fits.",
           implementation="Only the coefficient of sliding friction is clamped on named target and finger geoms. No changes to torsion or rolling friction, starting XY or arm/jaw commands. Grip candidates run from close-1 through decision+2. Retention candidates run after the source's first qualifying lift+3, ending before its first planned opening or lift+18. Downward extra acceleration applies for up to five controls, horizontal for two, both proportional to native mass. Sham restores original coefficients and applies exactly zero force.",
           selection="Independently select each family's highest source rate of one-sided loss: stable acquisition for grip; pre-held + opportunity + last-three-held in nominal and lost in candidate for retention. Source actual horizontal divergence from paired nominal over observable interval: median <=25mm, P90 <=75mm, fraction >150mm <=5%, maximum <=300mm. Ties select weaker candidate; if none pass, use nominal (failed intervention). Retain all arms, all unchanged outcomes, all source/fresh denominators, two-sided discordance, raw XYZ and outlier counts.",
           outcomes="Acquisition is held>=25mm by native bilateral contacts for three consecutive ticks by decision. Retention is held at all last three ticks of predeclared landmark with source planned jaws still closed. Post-lift failure eligible only if prior three consecutive held ticks by retention onset, nominal open-loop grip remaining closed for at least five more observations and native instant observed. Also report any three-tick consecutive non-held interval before planned opening. Never expose these quantities to observer.",
           frozen_observers="Original frozen seed11,22,33 causal_all,prefix_all,last_all,prefix_state,prefix_vision ensembles. Primary recognition scores acquired and held at each respective landmark; unchanged-source scores, no recalibration. Raw all-arm sensory control duplicate, confidence grouped by source instruction. Frozen root tangent receiver scores independently with its original gallery.")
    write(g/"protocol.json",json.dumps(p,indent=2,sort_keys=True)+"\n")
    print(sha(g/"protocol.json"),len(source),len(prospective),flush=True)


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
