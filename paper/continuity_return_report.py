"""Render the post-fit native replay comparisons alongside independently deployed policies."""
import argparse
import csv
import json
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from continuity_return import bank,digest,read,store


def table(head, rows):
    return "<table><thead><tr>"+"".join("<th>"+escape(str(v))+"</th>" for v in head)+"</tr></thead><tbody>"+"".join(
           "<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in r)+"</tr>" for r in rows)+"</tbody></table>"


def image(archive, out, names):
    w=1050; h=112*len(names)+30
    canvas=Image.new("RGB",(w,h),(245,246,241));d=ImageDraw.Draw(canvas)
    f=ImageFont.truetype("DejaVuSans.ttf",15);bold=ImageFont.truetype("DejaVuSans-Bold.ttf",16)
    for j,t in enumerate(("Same-start sham","Shifted object","Terminal if carried","Terminal if refreshed")):
        d.text((256+j*194,5),t,font=bold,fill="#183538")
    root=archive/"dec28_clock/branches_test"
    for i,name in enumerate(names):
        y=30+112*i
        with np.load(root/(name+"_late.npz")) as late,np.load(root/(name+"_early.npz")) as early,np.load(root/(name[:-1]+"0_late.npz")) as sham:
            d.text((5,y+10),name[:-3],font=bold,fill="#183538")
            choice="Refresh rescued goal" if bool(early["success"]) else "Carry preserved goal"
            d.text((5,y+43),choice,font=f,fill="#286364")
            d.text((5,y+70),"Decision at tick "+str(int(late["at"])),font=f,fill="#183538")
            views=(sham["decision_rgb"],early["decision_rgb"],late["rgb"][-1],early["rgb"][-1])
            for j,v in enumerate(views):
                canvas.paste(Image.fromarray(v).resize((101,101)),(268+j*194,y+2))
    canvas.save(out/"changed-goals.jpg",quality=94)


def main(root,out):
    data=read(out/"replay.json");fit=read(out/"sealed_fit.json")
    rows=list(csv.DictReader((out/"branches.csv").open()));real={r["key"]:r for r in bank(root,"test")}
    assert data["fit_sha"]==digest(out/"sealed_fit.json")
    names=[r["key"] for r in rows if r["late_goal"]!=r["early_goal"]]
    image(root,out,names)
    methods={"keep_to_10":"Carry the current plan to tick 10","refresh_at_2":"Always refresh at tick 2","issued_GeoAAC_binary":"Issued-plan GeoAAC, binary mapping","detect_then_refresh":"Refresh when the detector fires","source_selected":"Source-selected return rule","full_geometry":"Mixed-state geometry","full_direct":"Learned direct readout","hindsight_goal_only":"Hindsight terminal ceiling"}
    clusters=sorted({v["task"] for v in real.values()});rng=np.random.default_rng(422);boot=rng.integers(len(clusters),size=(20000,len(clusters)))
    common={}
    for method in methods:
        vals=[]
        for r in rows:
            x=real[r["key"]];c=int(r[method])
            if x["success"][0] and x["success"][c]:
                vals.append((x["task"],x["steps"][c]-x["steps"][0],x["calls"][c]-x["calls"][0]))
        # The ratio of clustered sums retains the paired successful-episode estimand.
        vs=[[sum(x[j] for x in vals if x[0]==t) for j in (1,2)]+[sum(x[0]==t for x in vals)] for t in clusters]
        sampled=np.array(vs)[boot].sum(1)
        common[method]=dict(both_solve=len(vals),delta_steps=int(sum(x[1] for x in vals)),delta_calls=int(sum(x[2] for x in vals)),
                            steps_per_common_success_interval=np.quantile(sampled[:,0]/sampled[:,2],[.025,.975]).tolist())
    repeated=data["pairs"];changed=sum(x["effect_sham"]!=x["effect_shift"] for x in repeated)
    lo=data["retrospective"];cmp=lo["full_direct"]["all"]
    intro="<h1>When is an early requery worth spending?</h1><p>The external target moved 65 mm midway through an issued π0.5 plan, or stayed in place in the matched sham. A small detector recognized the shift in 21 of 24 cases and the sham in 22 of 24. Its score rose on every matched displacement. Immediately replanning whenever the detector fired lost two tasks that the current plan would have solved. It rescued none.</p>"
    body=[intro,"<h2>One controlled decision, two real futures</h2>",
          "<p>Starting with the same physics, cameras and issued plan, the simulator ran two trajectories to its official terminal predicate or time limit. One refreshed at tick 2. The other continued the issued plan and refreshed at tick 10. Both returned to the common schedule at tick 12, then refreshed every eight. Each policy below chooses between these already-executed futures. Different completion times can change the total number of queries across a whole episode.</p>"]
    body.append(table(["At the sealed decision","Solved / 48","Early choices","Gains / losses vs carry","Total π0.5 queries","Steps saved on common successes"],[
        [label,lo[k]["all"]["success"],lo[k]["all"]["early"],str(lo[k]["all"]["gained_against_carry"])+" / "+str(lo[k]["all"]["lost_against_carry"]),lo[k]["all"]["calls"],str(-common[k]["delta_steps"])+" across "+str(common[k]["both_solve"])] for k,label in methods.items()]))
    body+=["<p>The direct readout selected the one rescue and avoided three harmful early replacements. Its +1/48 difference from always carrying has an eight-instruction cluster-bootstrap 95% interval of "+f"{cmp['interval_pp'][0]:+.1f} to {cmp['interval_pp'][1]:+.1f} percentage points. The geometric readout preserved all the same solved starts as carrying. All four outcome-changing decisions were in displaced conditions. Both choices solved the same 23/24 sham cases.</p>",
           "<h2>Every start where the decision changed the goal</h2>",
           '<img src="changed-goals.jpg" alt="Four paired native cases showing the unperturbed camera, actual shifted object, and terminal frame for each branch.">',
           "<h2>What happened when policies controlled every boundary?</h2>"]
    deployed=data["deployed_earlier_study"]
    body.append(table(["Freely deployed clock","Clean / 24","Shifted / 24","Total / 48","Actual queries"],[
        [k,deployed["none"]["totals"][k]["solved"],deployed["shift"]["totals"][k]["solved"],deployed["all"]["totals"][k]["solved"],deployed["all"]["totals"][k]["calls"]]
        for k in ("fixed6","geo","geometry","direct")]))
    body+=["<p>The 192 separately archived free trajectories used fresh initializations and exactly two queries per completed 12-step block. Here <b>geo</b> is the published GeoAAC plan readout adapted to the common quota, and <b>geometry</b> is our mixed-history readout. The free direct readout’s 42/48 illustrates how the ranking can change after the controller starts choosing its own observation distribution. The detector and the source-selected gate have only the controlled branch evaluation.</p>",
           "<h2>Training, inputs and uncertainty</h2>",
           "<p>Fitting used 80 matched-condition training prefixes across eight instructions. Threshold and model choice used 16 cases from four other instructions. The retrospective final panel has 48 decision states from eight further instructions and 24 physical initializations, each evaluated with a sham and a displacement. The original branch results were already known in aggregate before this diagnostic. Each observed state carries a pair of actual native returns. Only four training pairs and four test pairs had unequal terminal outcomes.</p>",
           "<p>The detector uses causal external and wrist camera change relative to its two preceding observations, the issued controls and measured robot features. The matched sham frame at the decision instant is excluded. Detection AUC was "+f"{data['sham_vs_shift_auc']:.3f}. The return model also tried source thresholds for measured terminal benefit and a small trajectory-length term. Validation prioritized successful goals, then physical control count, then fewer early replacements. It selected always carrying. The published issued-plan baseline uses its actual pre-disturbance recommendation, so its matched sham/displaced decisions are identical. The evidence cannot support a claim that one architecture generally dominates.</p>",
           '<p><a href="branches.csv">Each held-out decision</a> · <a href="replay.json">Paired physical return data</a> · <a href="sealed_fit.json">Training lock</a> · <a href="common_success_cost.json">Matched-success cost and uncertainty</a></p>']
    store(out/"common_success_cost.json",common)
    (out/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>When is an early requery worth spending?</title><style>body{max-width:990px;margin:3rem auto;padding:0 1rem;font:17px/1.5 system-ui;color:#172f34}h1,h2{line-height:1.1}table{border-collapse:collapse;width:100%;font-size:15px}td,th{text-align:left;padding:.4rem;border-bottom:1px solid #cdd7d1}th{background:#eef3ef;vertical-align:bottom}img{width:100%}a{color:#1c6370}</style>'+"".join(body))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args();main(a.archive,a.out)
