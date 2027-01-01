"""Offline reader for the registered matched source-coverage and disturbance studies."""
import base64
from html import escape
import io
import json

import numpy as np
from PIL import Image

from coverage_data import COVERAGE, NATIVE, OUT, read_native
from data import read
from protocol import BASE, sha, save


def image_uri(views):
    strip=np.hstack(views)
    buf=io.BytesIO()
    Image.fromarray(strip).save(buf,format="WEBP",quality=92)
    return "data:image/webp;base64,"+base64.b64encode(buf.getvalue()).decode()


def build():
    summary=read(COVERAGE/"summary.json")
    panels={}
    for panel,folder in (("original_disturbed",BASE/"native/forks/disturbed"),("arrival_test",NATIVE/"test")):
        source=summary[panel]
        hist=read(OUT/"disturbed/enrolled.json") if panel=="original_disturbed" else read(COVERAGE/"sensors/test/enrolled.json")
        rows,_=read_native(folder,hist,list(source["all_alternatives"]))
        d=read(COVERAGE/panel/"decisions.json")
        result=read(COVERAGE/panel/"results.json")
        enrolled={r["id"]:r for r in hist}
        gallery=[]
        for j,key in enumerate(d["ids"]):
            r=rows[key]
            rec=dict(id=key,reached=r["reached"],strict=r["strict"],tick=enrolled[key]["fork"],
                     arm={name:dict(goal=bool(v["goal"]),steps=v["steps"],queries=v["pi_calls"]) for name,v in r["arms"].items()})
            with np.load(folder/"exposed"/(key+".npz")) as z:
                rec["instruction"]=str(z["instruction"])
                if rec["reached"]:
                    rec["photos"]=[image_uri(v) for v in z["rgb5"]]
            rec["choices"]={k.rsplit("/",1)[0]:v[j] for k,v in d["choices"].items() if k.endswith("/rank50")}
            gallery.append(rec)
        panels[panel]=dict(arms=source["all_alternatives"],gallery=gallery,
            options=list(source["primary"]), primary=source["primary"],
            n=source["enrolled"],reached=source["reached"],strict=source["strict"],oracle=source["oracle"],
            discordant=source["discordant"])
    support=summary["sources"];sources=summary["source_support"]
    scarcity=[]
    for regime,v in sources.items():
        for action,r in v.items():
            scarcity.append(f"<tr><td>{escape(regime)}</td><td>{escape(action)}</td><td>{r['gains']}</td><td>{r['losses']}</td><td>{r['ties']}</td></tr>")
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><title>When should a robot revise its plan?</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
:root{color-scheme:light;font-family:system-ui,sans-serif;background:#f9f8f3;color:#202a27}body{max-width:1050px;margin:auto;padding:30px 20px 80px}h1,h2{font-family:Georgia,serif;letter-spacing:-.025em}h1{font-size:clamp(34px,5vw,61px);max-width:840px}h2{margin-top:40px}p{max-width:80ch;line-height:1.5}select{padding:6px;background:white;border:1px solid #87918a;color:#172d22}label{display:inline-flex;gap:6px;align-items:center;margin:5px 9px 5px 0;font-size:.85em}table{border-collapse:collapse;max-width:100%;font-variant-numeric:tabular-nums;font-size:.92em}th,td{text-align:left;padding:7px 12px 7px 0;border-bottom:1px solid #d5d9d2}th{color:#445e4e}img{width:min(256px,42vw);image-rendering:auto}figure{margin:0}figcaption{font-size:.8em}#photos{display:flex;gap:8px;flex-wrap:wrap}.panel{background:white;padding:14px 16px;border:1px solid #d9ddd4}code{word-break:break-word}a{color:#006243}</style>
<h1>When should a robot revise its plan?</h1>
<p>This experiment compares four ways of training a selector on measured simulator outcomes. On each held state the robot can carry its original plan, spend another attention pass, or request a fresh π0.5 proposal. A second machine also measures a learned revision with the current cameras and the same revision with stale images. Each score below uses futures measured on the specified machine.</p>
<label>Independent physical cohort <select id="panel"><option value="arrival_test">Arrival-policy study</option><option value="original_disturbed">Original disturbance study</option></select></label>
<h2>Official task completions</h2><div id="population"></div><p id="summary"></p>
<h2>Which states received extra computation?</h2><p>Each model ranks the strict, reached opportunities for one intervention. Half receive it. The comparison holds the list of opportunities and the number of interventions constant. Whole-episode query totals can vary when the robot terminates earlier. Each native reached case paid one shared inspection. The common-position diagnostic also evaluated three trailing camera windows offline. Its comparison with the latest state matches intervention counts and uses the same extracted camera history. The native counts exclude this offline computation.</p>
<label>Intervention <select id="option"></select></label><label>Decision feature <select id="mode"><option value="common_turn">Common-position signed turn</option><option value="latest">Latest camera state</option><option value="turn">Relative-position signed turn</option></select></label>
<div id="rank"></div><p id="contrast"></p>
<h2>Actual camera histories</h2><p>Each picture shows the exterior and wrist views at the indicated control tick. The example uses the ranking sealed over all reached cases, before branch replay exposed any prefix mismatches.</p><label>Physical start <select id="case"></select></label><label>Source exposure <select id="regime"></select></label>
<div class="panel"><h3 id="instr"></h3><p id="caseinfo"></p><div id="photos"></div><div id="outcomes"></div></div>
<h2>Evidence available during training</h2><p>FIT_TEXT Selectors receive time, measured robot state and the held plan. Visual models additionally receive a camera state or the full signed change of its normalized tangent, measured over three real observations. The common-position version reads the last output of each overlapping window. The native task, layout and perturbation category are withheld from the selector.</p>
<details><summary>Native source rescues, harms and ties</summary><table><thead><tr><th>Training regime</th><th>Option</th><th>Rescues</th><th>Harms</th><th>Ties</th></tr></thead><tbody>SUPPORT_TABLE</tbody></table></details>
<p><a href="coverage-effects.pdf">Physical support and paired effects figure</a> · <a href="summary.json">Full summary</a> · <a href="models/weights_lock.json">Fit and fold receipt</a> · <a href="combined_lock.json">Both prospective choices</a></p>
<script type="application/json" id="data">PAYLOAD</script>
<script>
const P=JSON.parse(document.getElementById('data').textContent), el=id=>document.getElementById(id);
const regimes={clean_equal:'Ordinary states',shift_equal:'Perturbed states',mix_equal:'Half ordinary and half perturbed',both_expanded:'All ordinary and perturbed'};
const arms={carry:'Carry',extra_pass:'Cached attention pass',refresh:'Fresh π0.5 query',arrival:'Current-camera revision',stale:'Stale-camera revision'};
const table=(heads,rows)=>'<table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
function init(){let p=P[el('panel').value];el('option').replaceChildren(...p.options.map(x=>new Option(arms[x],x)));el('case').replaceChildren(...p.gallery.map((x,i)=>new Option(x.id,i)));el('regime').replaceChildren(...Object.keys(regimes).map(x=>new Option(regimes[x],x)));el('regime').value='mix_equal';el('population').innerHTML=table(['Physical option','Goals on all '+p.n+' starts'],Object.entries(p.arms).map(([k,v])=>[arms[k],v]));el('summary').textContent=p.reached+' starts reached their decision. '+p.strict+' had a verified common prefix. On '+p.discordant+' of those strict starts, at least two measured futures differed in success.';render();}
function render(){let p=P[el('panel').value],opt=el('option').value,mode=el('mode').value,rr=p.primary[opt][mode];el('rank').innerHTML=table(['Source exposure','Uses','Goals / '+p.strict,'Rescues','Harms'],Object.keys(regimes).map(k=>[regimes[k],rr[k].uses,rr[k].goals,rr[k].gains,rr[k].losses]));let a=rr.mix_minus_clean;el('contrast').textContent='Equal-size mixed exposure versus ordinary-only training gained '+a.gains+' and lost '+a.losses+' goals. The 95% interval from resampling entire instructions is '+(a.interval[0]*100).toFixed(1)+' to '+(a.interval[1]*100).toFixed(1)+' percentage points.';draw();}
function draw(){let p=P[el('panel').value],r=p.gallery[+el('case').value],reg=el('regime').value,opt=el('option').value,mode=el('mode').value;let supervised=(opt==='stale'?'arrival':opt),choice=r.choices[[reg,mode,supervised].join('/')];el('instr').textContent=r.instruction;el('caseinfo').textContent=r.reached?'Decision at tick '+r.tick+' · Selected '+(choice?arms[opt]:arms.carry)+' · '+(r.strict?'Exact physical prefix':'Prefix discrepancy'):'This episode ended before the registered decision.';el('photos').replaceChildren(...(r.photos||[]).map((url,i)=>{let f=document.createElement('figure'),img=new Image(),c=document.createElement('figcaption');img.src=url;img.alt='Exterior and wrist observations';c.textContent='Tick '+(r.tick-8+i*2);f.append(img,c);return f;}));el('outcomes').innerHTML=table(['Measured future','Goal','Applied controls','π0.5 queries'],Object.entries(r.arm).map(([a,v])=>[arms[a],v.goal?'Reached':'Missed',v.steps,v.queries]));}
el('panel').onchange=init;el('option').onchange=el('mode').onchange=render;el('case').onchange=el('regime').onchange=draw;init();
</script></html>"""
    text=(f"The source roster contained {support['fit']['enrolled']} training and {support['validation']['enrolled']} validation cases. "
          f"{support['fit']['eligible_groups']} training and {support['validation']['eligible_groups']} validation case groups supplied strict paired outcomes with both ordinary and perturbed observations.")
    page=page.replace("FIT_TEXT",escape(text)).replace("SUPPORT_TABLE","".join(scarcity)).replace("PAYLOAD",json.dumps(panels,separators=(",",":"),ensure_ascii=False).replace("<","\\u003c"))
    target=COVERAGE/"index.html";tmp=target.with_suffix(".part");tmp.write_text(page);tmp.replace(target)
    save(COVERAGE/"reader.json",dict(reader=sha(target),summary=sha(COVERAGE/"summary.json"),source=sha(__file__)))


if __name__=="__main__":
    build()
