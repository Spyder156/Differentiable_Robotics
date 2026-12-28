"""Publish all changed and unchanged paired outcomes, model rankings, and synchronized physical examples."""
import collections
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from gentle_physics import G,put,sha

def win(a,b):
    return float((a>b)+.5*(a==b))


def aggregate(items):
    if not items:return {"n":0,"accuracy":None,"tasks":0,"ci95":None}
    names=sorted({q[0] for q in items});scores=np.asarray([np.sum([z for t,z in items if t==k]) for k in names]);counts=np.asarray([sum(t==k for t,z in items) for k in names]);rs=np.random.default_rng(229).integers(len(names),size=(6000,len(names)))
    return dict(n=len(items),accuracy=float(scores.sum()/counts.sum()),tasks=len(names),ci95=np.quantile(scores[rs].sum(1)/counts[rs].sum(1),[.025,.975]).tolist() if len(names)>1 else None,
                by_task={k:dict(n=int(n),correct=float(s),fraction=float(s/n)) for k,n,s in zip(names,counts,scores)})


def score_pairs(data,scores,mode,subgroup,kind):
    records={r["id"]:r for r in data}
    by=collections.defaultdict(dict)
    for uid,r in records.items():
        if mode==r["mode"] or r["mode"]=="nominal":by[r["group"]][r["mode"]]=r
    verdict=collections.Counter(); evals=collections.defaultdict(list);rows=[]
    mark="decision" if kind=="acquisition" else "retention"; label="held_by_decision" if kind=="acquisition" else "held_at_retention"
    for group,arms in sorted(by.items()):
        n,a=arms["nominal"],arms[mode]
        if subgroup not in ("all",a["split"]):continue
        verdict["all_matched"]+=1
        if not (a["decision_available" if kind=="acquisition" else "retention_available"] and n["decision_available" if kind=="acquisition" else "retention_available"]):continue
        verdict["landmark_available"]+=1
        if kind=="retention" and not (a["retention_eligible"] and n["retention_eligible"]):continue
        verdict["eligible"]+=1
        verdict["nominal_positive"]+=int(n[label]);verdict["perturbed_positive"]+=int(a[label])
        if n[label]==a[label]:
            verdict["unchanged_positive" if a[label] else "unchanged_negative"]+=1
            continue
        verdict["hurts" if n[label] else "helps"]+=1
        u,v=(n,a) if n[label] else (a,n);task=a["task_name"];case={}
        if mark not in scores[u["id"]] or mark not in scores[v["id"]]:continue
        for m in scores[u["id"]][mark]:
            j=0 if kind=="acquisition" else 2
            su=scores[u["id"]][mark][m][j];sv=scores[v["id"]][mark][m][j]
            val=win(su,sv);evals[m].append((task,val));case[m]=[su,sv]
            if kind=="retention":
                lu=scores[u["id"]][mark][m][3];lv=scores[v["id"]][mark][m][3]
                evals[m+"_low_loss"].append((task,win(lv,lu)))
        rows.append(dict(group=group,positive=u["id"],negative=v["id"],scores=case))
    return dict(counts=dict(verdict),ranks={k:aggregate(x) for k,x in evals.items()},examples=rows)


def conditional(data,scores,split,kind,mode):
    key="decision" if kind=="acquisition" else "retention";label="held_by_decision" if kind=="acquisition" else "held_at_retention"
    strata=collections.defaultdict(list)
    for x in data:
        if x["split"]!=split or x["mode"]!=mode or key not in scores[x["id"]]:continue
        if kind=="retention" and not x["retention_eligible"]:continue
        strata[(x["task_name"],x["target"])].append(x)
    metrics=collections.defaultdict(list);avail=0
    for (task,_),rs in strata.items():
        p=[x for x in rs if x[label]];n=[x for x in rs if not x[label]]
        if not (p and n):continue
        avail+=1
        for m in scores[rs[0]["id"]][key]:
            j=0 if kind=="acquisition" else 2
            rates=[win(scores[a["id"]][key][m][j],scores[b["id"]][key][m][j]) for a in p for b in n]
            metrics[m].append((task,float(np.mean(rates))))
    return dict(heterogeneous_strata=avail,all_strata=len(strata),equal_stratum_rank={k:aggregate(v) for k,v in metrics.items()})


def film(up,down,episode,mark):
    clips=[]
    for row in (up,down):
        with np.load(G/"data"/row["split"]/(row["id"]+".npz")) as f:
            t=f["ticks"];ts=[int(f["ref_close"]),int(f["ref_lift"]),int(f["decision"] if mark=="decision" else f["retention_tick"])]
            ims=[]
            for v in ("rgb","wrist"):
                for step in ts:
                    i=int(np.argmin(abs(t-step)));ims.append(f[v][i])
            clips.append(np.concatenate(ims,axis=1))
    img=np.concatenate(clips,axis=0);Image.fromarray(img).save(episode)


def pct(x):
    if x is None:return "—"
    return f"{100*x:.1f}%"


def main():
    phy=json.loads((G/"physics_inventory.json").read_text());sel=json.loads((G/"selection.json").read_text());s=json.loads((G/"frozen_observers.json").read_text())
    data=phy["episodes"];scores=s["outputs"];methods=s["models"];paired={};strat={};by_id={r["id"]:r for r in data}
    for kind in ("acquisition","retention"):
        for mode in ("sham","grip_selected","retention_selected"):
            for split in ("all","newlayout","newtask"):
                paired["/".join((kind,mode,split))]=score_pairs(data,scores,mode,split,kind)
        for mode in ("nominal","grip_selected","retention_selected"):
            for split in ("newlayout","newtask"):
                strat["/".join((kind,mode,split))]=conditional(data,scores,split,kind,mode)
    out=dict(n=len(data),groups=len({r["group"] for r in data}),unique_native_starts=len({(r["task_name"],r["init"]) for r in data}),selection=sel["chosen"],physical=phy["by_mode"],by_split=phy["by_split"],
             paired=paired,within_condition=strat,physical_checks=phy["native_checks"],observer_checkpoints=s["checkpoints_sha256"],
             acquisition_receipt=sha(G/"mosaic_transfer/complete.json"),retention_receipt=sha(G/"retention_transfer/complete.json"))
    put(G/"summary.json",out)
    lines=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bounded grasp perturbations</title>',
           '<style>body{font:16px/1.55 system-ui;color:#20372c;background:#faf9f4;max-width:1080px;margin:auto;padding:30px 18px}h1{font-size:clamp(30px,5vw,52px);line-height:1.08}h2{margin-top:2em}table{border-collapse:collapse;width:100%;background:white}td,th{padding:8px;text-align:left;border-bottom:1px solid #ccd8cd;font-variant-numeric:tabular-nums}img{width:100%}a{color:#16684d}.scroll{overflow-x:auto}figcaption,small{color:#486156}</style>',
           '<a href="../index.html">Full study</a> · <a href="reader/index.html">Inspect all 147 target-phase groups</a><h1>Can the observer see a grasp fail under a small physical change?</h1>',
           '<p>We replayed the same seven arm and gripper commands in the same LIBERO scene. Only sliding friction or a short load on the intended object changed. We ran 640 calibration episodes across 64 target-phase groups (44 distinct native task/initial-state pairs) to select two physical changes, then froze them before running 588 further episodes. The test contains 147 matched target-phase groups across 105 distinct native task/initial-state pairs: 15 instructions and seven fresh starts each. Every observer and decision rule came from the original acquisition study.</p>',
           '<h2>Physical outcomes at the two predeclared landmarks</h2><p>Acquisition requires both pads on the named object at least 25 mm above its starting height for three ticks. Retention requires the same three-tick hold at the final observation before the source command opens, up to 18 ticks after the reference lift. The retention comparison includes only pairs already holding at perturbation onset with another five closed-jaw ticks available. All other cases remain in the total.</p>',
           '<div class="scroll"><table><tr><th>Native intervention</th><th>All pairs</th><th>Eligible</th><th>Nominal held</th><th>Changed held</th><th>Hurt / helped</th><th>Peak horizontal deviation median / P90</th></tr>']
    for kind,mode in (("acquisition","grip_selected"),("retention","retention_selected")):
        cc=paired[f"{kind}/{mode}/all"]["counts"];p=phy["by_mode"][mode]["xy_mm"]
        lines.append(f'<tr><td>{kind.capitalize()} · {html.escape(sel["chosen"][mode.split("_")[0]])}</td><td>{cc["all_matched"]}</td><td>{cc.get("eligible",0)}</td><td>{cc.get("nominal_positive",0)}</td><td>{cc.get("perturbed_positive",0)}</td><td>{cc.get("hurts",0)} / {cc.get("helps",0)}</td><td>{p["median"]:.1f} / {p["p90"]:.1f} mm</td></tr>')
    lines.append('</table></div><h2>How far the named target actually moved</h2><p>Distances are the peak difference from the nominal trajectory at any observed control up to the relevant landmark. The source selection constrained horizontal motion. XYZ also includes a target rising or dropping.</p><div class="scroll"><table><tr><th>Condition</th><th>XY median / P90 / max</th><th>XYZ median / P90 / max</th><th>XYZ ≤25 mm</th><th>XY >150 mm</th></tr>')
    for mode in ("grip_selected","retention_selected"):
        b=phy["by_mode"][mode];a,c=b["xy_mm"],b["xyz_mm"]
        f=lambda x:" / ".join(f"{x[k]:.1f}" for k in ("median","p90","maximum"))+" mm"
        lines.append(f'<tr><td>{mode}</td><td>{f(a)}</td><td>{f(c)}</td><td>{b["small_3d"]}/{b["all_pairs"]}</td><td>{a["above_150mm"]}/{b["all_pairs"]}</td></tr>')
    lines.extend(['</table></div>','<p>Horizontal divergence is measured from the matching nominal object trajectory. Vertical changes still count as changes in physical outcome. All 147 sham runs were checked for exact equality of both camera streams, measured robot state, control, named contact and task clauses.</p>',
                  '<h2>Frozen sensor readouts</h2><p>When the same controls produce opposite physical outcomes, does the observer give the successful member the higher score? The table gives the fraction correctly ordered. A dash indicates no informative pairs. Task-cluster intervals and the full unchanged denominators are available in the machine-readable summary.</p>',
                  '<div class="scroll"><table><tr><th>Endpoint</th><th>Instruction</th><th>Changed pairs</th>'])
    for k in methods:lines.append('<th>'+html.escape(k.replace("_"," "))+'</th>')
    lines.append('</tr>')
    figures=[]
    for kind,mode in (("acquisition","grip_selected"),("retention","retention_selected")):
        for split in ("newlayout","newtask"):
            r=paired[f"{kind}/{mode}/{split}"];cs=r["counts"]
            lines.append('<tr>'+''.join(f'<td>{v}</td>' for v in [kind,("familiar" if split=="newlayout" else "withheld"),cs.get("hurts",0)+cs.get("helps",0)]+[pct(r["ranks"].get(k,{}).get("accuracy")) for k in methods])+'</tr>')
            if not r["examples"]:continue
            ex=r["examples"][0];u=by_id[ex["positive"]];v=by_id[ex["negative"]];im=f"example_{kind}_{split}.png"
            film(u,v,G/im,"decision" if kind=="acquisition" else "retention")
            figures.append(f'<figure><img src="{im}" alt="Two identical-control trials recorded from exterior and wrist cameras"><figcaption>{html.escape(u["target"])} · {split} · {kind}. Top row held ({u["mode"]}), bottom row failed ({v["mode"]}). Three exterior columns then three wrist columns, at reference closure, lift and the scored landmark. First eligible discordant group in lexical order.</figcaption></figure>')
    lines.extend(['</table></div>',*figures,'<p><a href="summary.json">All paired effects and instruction intervals</a> · <a href="visibility.json">When each physical sensor first differs</a> · <a href="small_displacement.json">Recognition at ≤25 mm and ≤50 mm measured motion</a> · <a href="selection.json">Calibration receipt</a> · <a href="mosaic_transfer/complete.json">Eight-frame acquisition export</a> · <a href="retention_transfer/complete.json">Eight-frame retention export</a></p></html>'])
    (G/"index.html").write_text("".join(lines))
    from gentle_small import main as small_motion, annotate
    small_motion();annotate()
    from gentle_visibility import main as visibility
    visibility("score")
    from gentle_reader import build
    build()
    from report import main as update_index
    from publish import main as render_index
    update_index();render_index()
    put(G/"published.json",dict(summary_sha256=sha(G/"summary.json"),index_sha256=sha(G/"index.html"),native_cases=1228,prospective=588,matched_groups=147,receipts=[out["acquisition_receipt"],out["retention_receipt"]]))
    print("Complete",out["selection"],out["physical_checks"],flush=True)
if __name__=="__main__":main()
