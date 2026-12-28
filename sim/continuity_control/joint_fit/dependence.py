"""Preregister and audit same-weight deployment interventions for the jointly trained split motor."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def register(root):
    arm=root/"joint_channels";common=root/"joint_fit";src=json.loads((common/"protocol.json").read_text())
    fresh=[{**r,"roster":"same_weight"}for r in src["cases"]if r["roster"]=="primary"and r["init"]==16]
    d=dict(cases=fresh,conditions=["ablate_ema_ema","ablate_raw_raw"],common_training_protocol=sha(common/"protocol.json"),native_source=sha(common/"code/run.py"),
           exposure="All three treatments use the identical jointly trained EMA-arm/raw-jaw checkpoint for that seed. Each reads the current trajectory twice through that same ACT; the first arm takes the smoothed arm and jaw, the second the raw arm and jaw. The contemporaneously frozen full trial contributes its normal split (smoothed arm, raw jaw) trajectory on the same physical start.",
           endpoint="Initial state 16 across all 18 registered primary tasks × seeds 11/22. Add exactly two new physically executed interventions per seed/start (72), reuse the 36 native split executions from the 400-trial panel. Use the native success predicate and named simultaneous bilateral target 25 mm lift. Paired task-level intervals. Archive exact native start, applied command and all source proposal equality through the first divergent action. No model selection, new training or recalibration on any results. This deployment dependency check was registered before all trained physical outcomes.")
    p=arm/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==d
    else:
        assert not any((common/"native").glob("*.npz"))
        p.write_text(json.dumps(d,indent=2)+"\n")


def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def score(root):
    area=root/"joint_channels";common=root/"joint_fit";sys.path.insert(0,str(root/"code"))
    from protocol import save
    base=load("basecam",root/"code/score.py");chan=load("chanmeasure",root/"channels/code/score.py");joint=load("jointmetric",common/"code/score.py")
    spec=json.loads((area/"protocol.json").read_text());lock=json.loads((common/"native_lock.json").read_text());rows=[];hashes={};references={};bad=[]
    modes=("trained_ema_raw","ablate_ema_ema","ablate_raw_raw")
    for c in spec["cases"]:
        k=base.key(c);states={};values={}
        for m in modes:
            existing=m.startswith("trained")
            path=(common if existing else area)/"native"/(k+"_"+m+".npz")
            if existing:references[path.stem]=sha(path)
            else:hashes[path.stem]=sha(path)
            with np.load(path) as src:
                assert src["actor"]==lock["weights"][f"ema_raw_{c['seed']}"] and src["native_lock"]==sha(common/"native_lock.json")
                if not existing:assert src["protocol"]==sha(area/"protocol.json")
                t={n:src[n]for n in src.files if n!="rgb"};states[m]=t;values[m]=chan.measures(t)
        pairs={}
        for i,a in enumerate(modes):
            for b in modes[i+1:]:
                z=joint.physical_prefix(states[a],states[b],True);pairs[a+" vs "+b]=z
                if not z["exact"]:bad.append((k,a,b))
        rows.append(dict(**c,key=k,conditions=values,pairs=pairs))
    estimates={};paired={};different=[]
    for r in rows:
        v={m:r["conditions"][m]["success"]for m in modes}
        if len(set(v.values()))>1:different.append(dict(case=r["key"],outcomes=v))
    for seed in (11,22,None):
        scope=str(seed)if seed else "both";rr=[r for r in rows if seed is None or r["seed"]==seed];estimates[scope]={};paired[scope]={}
        for m in modes:
            estimates[scope][m]={}
            for metric in ("success","target_touch","target_grasp","held_lift"):
                eligible=[r for r in rr if r["conditions"][m][metric]is not None]
                estimates[scope][m][metric]=base.stats(eligible,[r["conditions"][m][metric]for r in eligible])
        for b in modes[1:]:
            paired[scope][b]={}
            for metric in ("success","held_lift"):
                eligible=[r for r in rr if r["conditions"][b][metric]is not None];vals=[r["conditions"][modes[0]][metric]-r["conditions"][b][metric]for r in eligible]
                paired[scope][b][metric]=dict(wins=vals.count(1),losses=vals.count(-1),ties=vals.count(0),estimate=base.stats(eligible,vals))
    assert len(hashes)==72 and len(references)==36 and len(rows)==36
    save(area/"rows.json",rows);save(area/"scores.json",dict(new_native=len(hashes),reused_normal=len(references),receipts=hashes,references=references,totals=estimates,paired=paired,
         mismatches=bad,prefix_comparisons=3*len(rows),new_ticks=sum(r["conditions"][m]["steps"]for r in rows for m in modes[1:]),disagreements=different))
    text=["# Does the fitted split motor need its two camera streams?","",
          "The three executions use the exact same learned checkpoint per seed. Each takes the same real camera, pose, instruction and actual previous command, then predicts two plans under two camera readings. Only the assignment of the arm and gripper coordinates changes. The normal split trajectories are reused from the independently frozen main panel.","",
          "| Same-weight deployment | Fit 11 completion | Fit 22 completion | Fit 11 held target lift | Fit 22 held target lift |","| --- | ---: | ---: | ---: | ---: |"]
    for m in modes:
        vals=[estimates[s][m][v]for v in ("success","held_lift")for s in ("11","22")]
        text.append("| "+m+" | "+" | ".join(f"{int(v['sum'])}/{v['n']}"for v in vals)+" |")
    for s in ("11","22"):
        for b in modes[1:]:
            v=paired[s][b]["success"];e=v["estimate"];l,h=e["task95"]
            text.append(f"- Fit {s}, normal split versus {b}: {v['wins']} wins, {v['losses']} losses, {v['ties']} ties; change {100*e['mean']:+.1f} percentage points (task-cluster 95% interval {100*l:+.1f} to {100*h:+.1f}).")
    text+=["",f"All 72 new native runs were retained. {108-len(bad)}/108 same-weight pair checks preserved exact native reset, command prefix, camera and measured state, and both underlying proposals through the first divergent applied command. {len(different)}/36 seed/start units had at least one disagreement on success. Full case identities, raw traces, model hashes and intervals are archived.",
           "","[Paired results and disagreements](scores.json) · [Prospective protocol](protocol.json) · [Main trained-policy viewer](../joint_fit/index.html)."]
    (area/"FINDINGS.md").write_text("\n".join(text)+"\n")
    viewer=load("joint_replay_builder",common/"code/present.py")
    assets=area/"replay";assets.mkdir(exist_ok=True)
    for r in rows:
        paths={m:(common if m=="trained_ema_raw"else area)/"native"/(r["key"]+"_"+m+".npz")for m in modes}
        viewer.write_trial(assets,r["key"],"matched same-weight deployment",paths,r["conditions"])
    names={"trained_ema_raw":"Learned split · EMA arm, raw jaw","ablate_ema_ema":"Same weights · both EMA","ablate_raw_raw":"Same weights · both raw"}
    choices="".join(f'<option value="{m}">{names[m]}</option>'for m in modes);discord={v["case"]for v in different}
    cases="".join(f'<option value="{r["key"]}" data-d="{int(r["key"] in discord)}">{r["suite"]} {r["task"]} · state {r["init"]} · fit {r["seed"]}</option>'for r in rows)
    template=(common/"code/viewer.html").read_text()
    start=template.index("<h1>");end=template.index("<h2>Inspect the same physical start</h2>")
    t=["<h1>Does the trained motor need its two camera streams?</h1><p>The weights are identical across every comparison. Each robot makes two ACT proposals per decision. Swapping both actuator sources to smoothed or both to current vision isolates the effect of the assigned visual stream at execution.</p>",
       "<table><tr><th>Same-weight controller</th><th>Fit 11 success</th><th>Fit 22 success</th><th>Fit 11 held target lift</th><th>Fit 22 held target lift</th></tr>"]
    for m in modes:
        vals=[estimates[s][m][v]for v in ("success","held_lift")for s in ("11","22")]
        t.append("<tr><td>"+names[m]+"</td>"+"".join(f"<td>{int(z['sum'])}/{z['n']}</td>"for z in vals)+"</tr>")
    t.append('</table><p><a href="FINDINGS.md">Paired results and confidence intervals</a> · <a href="../joint_fit/index.html">Main independently trained policy study</a></p>')
    html=(template[:start]+"".join(t)+template[end:]).replace("<!--MODE_OPTIONS-->",choices).replace("<!--CASE_OPTIONS-->",cases)
    html=html.replace("value='trained_ema_ema'","value='ablate_ema_ema'").replace('href="sentinel.json"','href="../joint_fit/sentinel.json"')
    html=html.replace("</style>","table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #b6c0b6;padding:7px;text-align:left}</style>")
    (area/"index.html").write_text(html)
    files={str(p.relative_to(area)):sha(p)for p in sorted(area.rglob("*"))if p.is_file()and "logs"not in p.parts and p.name not in ("verified.json","complete")}
    save(area/"verified.json",dict(new_native=72,reused=36,mismatches=bad,files=files))
    (area/"complete").write_text(sha(area/"verified.json")+"\n")

if __name__=="__main__":
    (register if sys.argv[1]=="register"else score)(Path(sys.argv[2]))
