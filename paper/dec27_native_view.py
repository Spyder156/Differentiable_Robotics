"""Render the six recorded native timing policies on a common simulator clock."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def frame_uri(rgb, wrist):
    primary = Image.fromarray(rgb).resize((136, 136))
    inset = ImageOps.expand(Image.fromarray(wrist).resize((49, 49)), border=1, fill="white")
    primary.paste(inset, (84, 84))
    buf = io.BytesIO()
    primary.save(buf, format="WEBP", quality=73)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def render(root):
    report = json.loads((root / "native_report.json").read_text())
    protocol = json.loads((root / "protocol.json").read_text())
    tasks = {row["task"]: row for row in protocol["instructions"]}
    if not report["complete"]:
        raise ValueError("The registered cohort is incomplete")
    rows = []
    for start in report["rows"]:
        task, init = start["task"], start["init"]
        records = {}
        for name in protocol["modes"]:
            path = root / "native" / f"t{task:02d}_i{init:02d}_{name}.npz"
            with np.load(path) as trial:
                records[name] = dict(t=trial["frame_times"].tolist(), cuts=trial["cuts"].tolist(),
                                     success=bool(trial["success"]),
                                     frames=[frame_uri(a,b) for a,b in zip(trial["rgb"],trial["wrist"])])
        rows.append(dict(task=tasks[task].get("text") or tasks[task].get("instruction") or f"Task {task}",
                         init=init, records=records))
    template = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>When to ask for another action plan</title><style>
    *{box-sizing:border-box}body{font:16px/1.5 system-ui;max-width:1080px;padding:16px;margin:auto;background:#faf9f3;color:#153b35}h1{font:normal 38px Georgia;margin-bottom:.25em}label{display:block;padding:.4rem 0}select,button{font:inherit;max-width:100%}input{width:min(75vw,650px)}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}article{background:#edf0e9;padding:12px}h2{font-size:16px;margin:0 0 6px}img{width:100%;max-width:250px}p{max-width:78ch}.note{color:#40615d}a{color:#066b51}</style>
    <h1>When to ask for another action plan</h1><p>Six replanning rules drive the same frozen π0.5 policy from the same physical start. The large image shows the external camera. The inset shows the wrist. Each counter gives the number of motor calls issued by the displayed control tick. An episode that ends early holds its final frame.</p>
    <label>Instruction and start <select id="trial"></select></label><label>Control tick <input id="step" type="range" min="0" step="1" value="0"> <output id="count"></output></label><button id="next">Next motor call</button> <button id="diff">Next start with different outcomes</button><p class="note">Images were saved every twelve controls and at the endpoint. The controls and motor calls were recorded every tick.</p><main></main>
    <script>const data=STUDY_DATA;const names={signed_1:'Signed turn · current plan',direct_1:'Direct gate · current plan',scalar_1:'Turn magnitude · current plan',fixed8:'Fixed eight',shift_signed:'Signed turn · delayed one block',signed_0:'Signed turn · plan hidden'};
    const $=x=>document.querySelector(x), sel=$('#trial'),slider=$('#step');
    for(const [i,r] of data.entries())sel.add(new Option(r.task+' · init '+r.init,i));
    function draw(){const tick=+slider.value;$('#count').value=tick;const panel=$('main');panel.replaceChildren();
      for(const [name,a] of Object.entries(data[sel.selectedIndex].records)){const end=a.t[a.t.length-1],j=a.t.findLastIndex(v=>v<=tick);
      const card=document.createElement('article'),title=document.createElement('h2'),img=new Image(),info=document.createElement('div');title.textContent=names[name];img.src=a.frames[j];img.alt=title.textContent+' at tick '+a.t[j];
      info.textContent='Image '+a.t[j]+' · '+a.cuts.filter(v=>v<=tick).length+' calls'+(tick>=end?' · '+(a.success?'solved':'timed out'):'');
      card.append(title,img,info);panel.append(card);}}
    function reset(){slider.max=Math.max(...Object.values(data[sel.selectedIndex].records).map(a=>a.t.at(-1)));slider.value=0;draw();}
    sel.onchange=reset;slider.oninput=draw;$('#next').onclick=()=>{const ticks=Object.values(data[sel.selectedIndex].records).flatMap(a=>a.cuts).filter(t=>t>+slider.value);slider.value=ticks.length?Math.min(...ticks):slider.max;draw();};
    function split(r){return new Set(Object.values(r.records).map(a=>a.success)).size>1;}
    $('#diff').disabled=!data.some(split);$('#diff').onclick=()=>{for(let d=1;d<=data.length;d++){let j=(sel.selectedIndex+d)%data.length;if(split(data[j])){sel.selectedIndex=j;reset();slider.value=slider.max;draw();break;}}};reset();</script></html>"""
    (root / "native.html").write_text(template.replace("STUDY_DATA",json.dumps(rows,separators=(",",":")).replace("</","<\\/")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
