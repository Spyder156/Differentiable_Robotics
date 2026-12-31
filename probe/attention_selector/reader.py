"""Present every source-frozen option and the actual paired camera futures in one offline file."""
import base64
import html
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image

from protocol import OUT,BASE,save,sha
from data import read

LABELS={"return/schedule":"Clock","return/robot_plan":"Robot and active plan","return/latest":"Latest visual state",
        "return/history":"Three observed states","return/turn":"Relative-slot turn","time/common_turn":"Common-position turn",
        "time/static_turn":"Repeated-image turn","imitation/turn":"Imitation-trained relative turn","imitation/common_turn":"Imitation-trained common turn"}


def sprite(f,t,arrival=None):
    with np.load(f) as z:
        times=z["frame_ticks"].astype(int);images=z["frames"]
        desired=(t,t+16,t+48,int(z["steps"]))
        indices=np.maximum(0,np.searchsorted(times,desired,side="right")-1)
        selected=images[indices].copy();times_used=times[indices].copy()
        if arrival is not None:
            size=(selected.shape[3],selected.shape[2])
            selected[0]=np.stack([np.asarray(Image.fromarray(camera).resize(size,Image.Resampling.BICUBIC)) for camera in arrival]);times_used[0]=t
        img=Image.fromarray(np.vstack([np.hstack(list(selected[:,v])) for v in range(2)]))
        b=io.BytesIO();img.save(b,"WEBP",quality=90,method=3)
        return dict(u="data:image/webp;base64,"+base64.b64encode(b.getvalue()).decode(),t=times_used.tolist(),
            n=int(z["steps"]),p=len(z["pi_ticks"]),passes=int(z["passes"].sum()),inspections=len(z["inspect_ticks"]))


def report(root,part):
    f=root/part
    sec=read(f/"secondary_results.json")["cohorts"];strict=sec["strict"];allc=sec["all"]
    donor=read(f/"donor_results.json");d=read(f/"decisions.json");other=read(f/"time_decisions.json")
    budget={}
    for arm,opt in enumerate(("extra_pass","refresh"),1):
        stats=strict["options"][opt];budget[opt]=[]
        for method,name in LABELS.items():
            if method not in stats["policies"]:continue
            r=stats["policies"][method];dc=r["against_direct"];lo,hi=dc["interval"]
            budget[opt].append(dict(method=name,goals=r["goals"],offers=r["spent"],rescued=r["rescues_acquired"],spoiled=r["harms_acquired"],
                direct=dc["gains"]-dc["losses"],interval=f"{100*lo:.1f} to {100*hi:.1f}"))
    enrollment=read(f/"enrolled.json");reward=read(f/"rewards.json")["rows"];observed={k:i for i,k in enumerate(d["observed"])}
    entries=[]
    for row in enrollment:
        cid=row["id"];ix=observed.get(cid);truth=reward[cid];future={}
        with np.load(BASE/"native/forks"/part/"exposed"/(cid+".npz")) as z:
            instruction=str(z["instruction"]);arrival=z["rgb"][-1] if bool(z["reached"]) and truth["strict"] else None
        for arm in ("carry","extra_pass","refresh"):future[arm]=sprite(BASE/"native/raw"/part/(cid+"__"+arm+".npz"),row["fork"],arrival)
        predictions={}
        if ix is not None:
            for m in ("turn","latest","history","schedule"):
                predictions[m]=[d["scores"][m][opt][ix] for opt in ("extra_pass","refresh")]
            predictions["common_turn"]=[other["scores"]["common_turn/"+opt][ix] for opt in ("extra_pass","refresh")]
        entries.append(dict(id=cid,instruction=instruction,tick=row["fork"],reached=truth["reached"],exact=truth["strict"],goals=truth["goals"],future=future,pred=predictions))
    return dict(entries=entries,budgets=budget,strict=strict,allc=allc,donor=donor)


def table(part,arm):
    return '<table><thead><tr><th>Source-trained selector</th><th>Offers</th><th>Goals</th><th>Rescued</th><th>Spoiled</th><th>Paired effect vs latest, 95% task interval (pp)</th></tr></thead><tbody>'+''.join(
        f'<tr><td>{html.escape(r["method"])}</td><td>{r["offers"]}</td><td>{r["goals"]}</td><td>{r["rescued"]}</td><td>{r["spoiled"]}</td><td>{r["interval"]}</td></tr>' for r in part["budgets"][arm])+'</tbody></table>'


def make(root=OUT,part="test"):
    data=report(root,part);strict=data["strict"];raw=data["allc"];fams=strict["options"]
    counts=fams["refresh"]["goals"];source=read(root/"models/weights_lock.json")
    doc="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Choosing when to compute again</title><style>
body{margin:0;background:#f5f5ee;color:#1a383c;font:16px/1.6 system-ui,sans-serif}main{width:min(1120px,94vw);margin:3rem auto}h1,h2,h3{font-family:Georgia,serif;line-height:1.13}h1{font-size:clamp(38px,5vw,70px);max-width:920px}h2{font-size:32px;margin-top:2.6rem}nav{border-bottom:1px solid #a5b9b4;padding:0 0 1rem}a{color:#146668}strong{font-weight:680}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:.52rem .7rem;text-align:left;border-bottom:1px solid #cad4cc}th{color:#2c555a}.controls{display:flex;gap:1rem;align-items:center;flex-wrap:wrap}select,button{font:inherit;padding:.3em .6em}article{background:white;padding:1.25rem;border:1px solid #b7c5bc}#futures{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}article img{width:100%;image-rendering:pixelated}small{color:#456066}.reading{max-width:820px}@media(max-width:800px){#futures{grid-template-columns:1fr}}
</style><main><nav><a href="../index.html">Attention study</a> · <a href="time_geometry.html">Temporal position experiment</a> · <a href="slot-geometry.pdf">Download figure</a></nav>
<h1>Which observation is worth another computation?</h1><p class="reading">A released robot policy has already issued ten commands. At an enrolled physical state, three simulators continue from the same history. One keeps the existing plan, one runs the trained refiner a second time on the cached plan, and one queries the original π0.5 policy on the current cameras. The label is whether the robot ultimately completes the instruction.</p>
<h2>How often the choice could matter</h2><p class="reading">SUMMARY</p><div class="scroll">SUPPORT</div>
<h2>Where the frozen selectors spent their budget</h2><p class="reading">Each comparison spends an option on half of the exact reached cases. Every score was locked before release of the terminal outcomes. The matched-count table ranks independent physical starts. Repeated whole-episode scheduling and its actual compute budget are evaluated separately.</p><h3>Second attention pass on the cached proposal</h3><div class="scroll">PASS_TABLE</div><h3>Fresh foundation query on current images</h3><div class="scroll">QUERY_TABLE</div>
<h2>Inspect one physical decision</h2><div class="controls"><label>Case <select id="cases"></select></label><button id="different">Find differing outcomes</button></div><h3 id="task"></h3><p id="status"></p><div id="futures"></div><p><small>Each strip shows exterior and wrist images at four reported native ticks. A goal can end before a later requested image.</small></p><div class="scroll"><table><thead><tr><th>Frozen score</th><th>Extra-pass utility</th><th>Refresh utility</th></tr></thead><tbody id="pred"></tbody></table></div>
<h2>Why the temporal coordinate matters</h2><p class="reading">In 132 source-validation windows the exact same image repeated across learned time slots produced a median bend of 1.75, compared with 1.58 under real visual changes. Encoding each successive observation at the same final position gave zero under repetition and a median bend of 1.27 on changing cameras. <a href="time_geometry.html">Explore the actual image sequences and embedding paths.</a></p>
<h2>Exposure and interpretation</h2><p class="reading">The selector trains on actual LIBERO returns from 18 short instructions, validates on a separate layout, and tests on 12 excluded short instructions and all ten long instructions. π0.5 itself already has LIBERO training exposure. Calling the same refiner again costs an attention pass. Refreshing the full policy invokes the more expensive foundation model. All applicants pay for sensing at the decision. Return differences are paired within state; uncertainty resamples entire instructions.</p><p><a href="results.json">Full numerical report</a> · <a href="test/secondary_results.json">Shared-coordinate results</a> · <a href="test/donor_results.json">Task-matched transferred decisions</a> · <a href="test/all_choices_lock.json">Blind decision receipt</a></p>
<script>const rows=DATA,el=x=>document.getElementById(x);rows.forEach((c,i)=>el('cases').add(new Option(c.id,i)));let idx=0;function draw(){idx=+el('cases').value;let row=rows[idx];el('task').textContent=row.instruction;el('status').textContent=(row.reached?(row.exact?'Exact matched fork':'Pre-fork discrepancy'):'Goal ended before the enrolled fork')+' · decision '+row.tick;const opts=['carry','extra_pass','refresh'],labels=['Execute the held plan','Refine the cached plan','Request a fresh plan'];el('futures').replaceChildren();let source=document.createElement('template');opts.forEach((o,j)=>{let f=row.future[o];let box=document.createElement('article');box.innerHTML='<b>'+labels[j]+'</b><p>'+(row.goals[j]?'Goal reached':'Goal missed')+'</p><img alt="Exterior and wrist observations in physical time" src="'+f.u+'"><small>Frames '+f.t.join(' · ')+'<br>'+f.n+' applied controls · '+f.p+' foundation calls · '+f.passes+' motor passes · '+f.inspections+' inspections</small>';el('futures').append(box)});el('pred').innerHTML=Object.entries(row.pred).map(([k,v])=>'<tr><td>'+k+'</td><td>'+v[0].toFixed(3)+'</td><td>'+v[1].toFixed(3)+'</td></tr>').join('')}el('cases').onchange=draw;el('different').onclick=()=>{for(let n=1;n<=rows.length;n++){let j=(n+idx)%rows.length;if(rows[j].exact&&new Set(rows[j].goals).size>1){el('cases').selectedIndex=j;draw();return}}};draw()</script></main>"""
    text=(f'{raw["n"]} enrolled opportunities across 22 instructions, {raw["options"]["refresh"]["reached"]} reached their decision and {strict["n"]} had exact sensor, action, plan and physical prefixes. '
          f'On those {strict["n"]}, carry solved {counts[0]}, the cached second pass solved {counts[1]}, and the fresh query solved {counts[2]}.')
    support='<table><thead><tr><th>Compared with carry</th><th>Rescues</th><th>Harms</th><th>Same outcome</th></tr></thead><tbody>'+''.join(
        f'<tr><td>{label}</td><td>{fams[opt]["eligible_rescues"]}</td><td>{fams[opt]["eligible_harms"]}</td><td>{fams[opt]["ties"]}</td></tr>'
        for opt,label in (("extra_pass","Extra attention"),("refresh","Fresh foundation query")))+'</tbody></table>'
    doc=doc.replace("SUMMARY",text).replace("SUPPORT",support).replace("PASS_TABLE",table(data,"extra_pass")).replace("QUERY_TABLE",table(data,"refresh")).replace("DATA",json.dumps(data["entries"],separators=(",",":")).replace("</","<\\/"))
    page="index.html" if part=="test" else "disturbed.html"
    if part=="disturbed":
        doc=doc.replace("<h1>Which observation is worth another computation?</h1>", "<h1>Does unexpected hand motion change the value of a new query?</h1><p>On a fresh layout for each held instruction, the same commanded action sequence receives a signed or neutral four-control X pulse before the fork. Every selector and threshold is frozen from the original source experiment.</p>")
        doc=doc.replace('href="test/','href="disturbed/')
    if (root/"disturbed/secondary_results.json").is_file():doc=doc.replace('</nav>',' · <a href="index.html">Original forks</a> · <a href="disturbed.html">Disturbance control</a></nav>')
    tmp=root/(page+".part");tmp.write_text(doc);tmp.replace(root/page)
    save(root/("reader_verified.json"if part=="test"else "disturbed_reader_verified.json"),dict(cases=len(data["entries"]),true_futures=3*len(data["entries"]),sha=sha(root/page)))

if __name__=="__main__":make()
