"""Show genuine carry and replan trajectories from the same state, including failures and unchanged outcomes."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from bank import R

BODY='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Native recovery outcomes</title><style>*{box-sizing:border-box}body{margin:0;background:#faf9f4;color:#1b2c2a;font:16px/1.45 system-ui}main{max-width:1240px;margin:auto;padding:26px 22px}h1{font-size:clamp(30px,4.4vw,50px);letter-spacing:-.045em;margin:10px 0}h2{font-size:18px;margin:.5em 0}p{max-width:84ch}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:12px 0}button,select{font:inherit;padding:.4em;border:1px solid #849a93;border-radius:4px;background:white;max-width:100%}input{flex:1;min-width:160px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px}article{border-top:2px solid #488273}canvas{width:100%;height:auto;display:block}small{color:#53655e}a{color:#006b67}b.ok{color:#09714e}b.fail{color:#984917}#fact{font-variant-numeric:tabular-nums}@media(max-width:600px){main{padding:14px 10px}.grid{grid-template-columns:repeat(2,minmax(130px,1fr))}}</style><main><a href="../reader/index.html">Acquisition reader</a> · <a href="../atlas/index.html">Turn atlas</a><h1>When did a retry change the outcome?</h1><p>Each column runs a real LIBERO simulation from the same initial physical state. The controls are identical up to the intervention. The synchronized playback holds a finished branch on its last recorded image.</p><div class="controls"><label>Experiment <select id="study"></select></label><label>Outcome <select id="filter"><option value="all">All examples</option><option value="benefit">Retry gained a goal</option><option value="harm">Retry lost a goal</option><option value="other opportunity">Other timing changed goal</option><option value="same goal outcome">Same endpoint</option></select></label><label>Matched case <select id="case"></select></label></div><p id="spec"></p><div class="controls"><button id="play">Play</button><button id="decision">Decision tick</button><button id="terminal">End of rollout</button><input id="slider" type="range" min="0" value="0" aria-label="Control tick"><b id="tick"></b></div><div class="grid" id="grid"></div><p id="fact"></p><p><small>Every eighth native control was photographed. Contact and height below use the actual native step. Example selection first finds prespecified cases of benefit and harm per instruction, with same-outcome controls; all registered states enter the aggregate counts.</small></p><a href="../index.html">Read the full results</a></main><script src="rollouts.js"></script><script>
const $=k=>document.getElementById(k),D=window.ROLLS;let data,examples,movies,active,t=0,timer=0;Object.keys(D).forEach(k=>$('study').add(new Option(D[k].name,k)));function study(){data=D[$('study').value];examples=data.examples.filter(v=>$('filter').value==='all'||v.reason===$('filter').value);if(!examples.length){$('filter').value='all';examples=data.examples;}$('case').innerHTML='';examples.forEach((v,j)=>$('case').add(new Option(v.id+' · '+v.reason,j)));let first=examples.findIndex(v=>v.reason==='benefit'||v.reason==='harm');if(first>=0)$('case').value=first;change()}function change(){clearInterval(timer);timer=0;$('play').textContent='Play';active=examples[+$('case').value];movies=[];$('grid').innerHTML='';$('spec').textContent=active.instruction+' · '+active.mode+' · native initialization '+active.init+' · held-out instruction '+(active.heldout?'yes':'no');$('fact').textContent=active.notes;$('slider').max=Math.max(...active.arms.map(a=>a.terminal));t=active.decision;$('slider').value=t;active.arms.forEach((a,j)=>{let node=document.createElement('article');node.innerHTML='<h2>'+a.label+'</h2><b class="'+(a.goal?'ok':'fail')+'">'+(a.goal?'Goal reached':'Timed out')+' · '+a.terminal+' controls</b><canvas id="c'+j+'" width="128" height="64"></canvas><small>Exterior and wrist</small><p id="p'+j+'"></p>';$('grid').appendChild(node);let im=new Image();movies[j]=im;im.onload=draw;im.src=a.image});draw()}function draw(){if(!active)return;$('tick').textContent='Tick '+t;active.arms.forEach((a,j)=>{let i=a.frames.findIndex(v=>v>t)-1;if(i<0)i=t>=a.frames.at(-1)?a.frames.length-1:0;let e=$('c'+j),im=movies[j];if(e&&im&&im.complete&&im.naturalWidth)e.getContext('2d').drawImage(im,(i%6)*128,Math.floor(i/6)*64,128,64,0,0,128,64);const u=Math.min(t,a.terminal);$('p'+j).textContent=(a.grasp[u]?'Bilateral target contact':'No bilateral target contact')+' · rise '+a.mm[u].toFixed(1)+' mm · '+(a.start<0?'carry':t<a.start?'before retry':'retry active')})} $('filter').onchange=study;$('terminal').onclick=()=>{t=+$('slider').max;$('slider').value=t;draw()};$('study').onchange=study;$('case').onchange=change;$('slider').oninput=()=>{t=+$('slider').value;draw()};$('decision').onclick=()=>{t=active.decision;$('slider').value=t;draw()};$('play').onclick=()=>{if(timer){clearInterval(timer);timer=0;$('play').textContent='Play'}else{timer=setInterval(()=>{t=(t+2)%(+$('slider').max+1);$('slider').value=t;draw()},60);$('play').textContent='Pause'}};study()</script></html>'''


def build(kind,folder):
    area=R/kind;proto=json.loads((area/"protocol.json").read_text());lock=json.loads((area/"decision_lock.json").read_text());out=json.loads((area/"outcomes.json").read_text())
    rows=[json.loads(v) for v in (area/"manifest.jsonl").read_text().splitlines() if json.loads(v)["split"]=="test"]
    tracker=kind=="tracking";arms=proto["actions"] if tracker else proto["native_branches"];records=out["paths"] if tracker else out["cases"]
    mode= "learned" if tracker else "decision";listings=[];cases=set();null=0
    archive=area/("paths" if tracker else "branches")/"test"
    for r in sorted(rows,key=lambda v:v["id"]):
        uid=r["id"];results=records[uid];difference=results[mode]["goal"]-results["carry"]["goal"];category=("benefit" if difference>0 else "harm" if difference<0 else "other opportunity" if min(results[k]["goal"] for k in arms)!=max(results[k]["goal"] for k in arms) else "same goal outcome")
        k=(r["task_name"],category)
        if k in cases or category=="same goal outcome" and null>=3:continue
        cases.add(k);null+=int(category=="same goal outcome");meta=proto["tasks"][r["task_name"]]
        if tracker:gate="retry" if lock["choices"]["prefix_all"][uid] else "carry"
        else:gate=lock["choices"]["prefix_all_decision_b50"][uid]
        gate_score=lock["scores"][uid]["scores"]["prefix_all"][0] if tracker else None
        q=dict(id=uid,reason=category,group=r["group"],init=r["init"],mode=r["mode"],heldout=r["heldout"],instruction=meta["instruction"],arms=[],
               notes="Frozen full-prefix gate selected "+gate+" for this state."+("" if gate_score is None else f" Estimated stable-acquisition probability {gate_score:.3f}."))
        with np.load(area/"prefix/test"/(uid+".npz")) as f:q["decision"]=int(f["decision"])
        for arm in arms:
            with np.load(archive/(uid+"_"+arm+".npz")) as f:
                idx=int(f["truth_target"]);rgb=f["rgb"];wr=f["wrist"];frame=f["frames"].tolist()
                canvas=Image.new("RGB",(6*128,64*((len(frame)+5)//6)))
                for j,(a,b) in enumerate(zip(rgb,wr)):
                    canvas.paste(Image.fromarray(np.concatenate([a,b],1)),((j%6)*128,(j//6)*64))
                name=kind+"_"+uid+"_"+arm+".webp";canvas.save(folder/name,format="WEBP",lossless=True,method=2)
                q["arms"].append(dict(label=arm,terminal=int(f["terminal_tick"]),goal=bool(f["goal"]),start=int(f["started"]),frames=frame,image=name,
                          mm=((f["truth_positions"][:,idx,2]-f["truth_z0"][idx])*1000).round(2).tolist(),grasp=f["truth_grasp"][:,idx].astype(int).tolist()))
        listings.append(q)
    return dict(name="Visual tracking at the same retry" if tracker else "Earlier and later retries",examples=listings)
def main():
    dest=R/"control_reader";dest.mkdir(exist_ok=True);payload={k:build(k,dest) for k in ("recovery","tracking")}
    (dest/"rollouts.js").write_text("window.ROLLS="+json.dumps(payload,separators=(",",":"))+";")
    (dest/"index.html").write_text(BODY)
if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--html-only"]:
        target=R/"control_reader/index.html";assert target.is_file()
        target.write_text(BODY)
    else:main()
