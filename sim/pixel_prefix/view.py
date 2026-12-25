"""Render real motor-query inputs and original versus synchronized endpoints."""
import argparse
import json
from pathlib import Path

import numpy as np

from sim.foundation_resources.pixel_view import NAMES, frame_url


def endpoint(path):
    with np.load(path) as archive:
        return {
            "image": frame_url(archive["rgb"][-1]),
            "wrist": frame_url(archive["wrist"][-1]),
            "success": bool(archive["success"]),
            "steps": int(archive["steps"]),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    report = json.loads((args.root / "outcomes.json").read_text())
    selection = json.loads((args.root / "selection.json").read_text())
    if report["complete_pairs"] != selection["total"]:
        raise ValueError("The replay viewer requires the entire selected panel")
    cards = []
    for case, row in zip(report["cases"], selection["rows"]):
        key = case["key"]
        if key != row["key"]:
            raise ValueError("Evidence does not match the registered selection")
        stem = f"t{row['task']:02}_i{row['init']:02}"
        with np.load(args.root / "native" / (key + "__common.npz")) as archive:
            queries = [
                dict(t=int(t), image=frame_url(image), wrist=frame_url(wrist),
                     finger_pair=q[-2:].round(5).tolist(), plan=plan.round(4).tolist())
                for t, image, wrist, q, plan in zip(
                    archive["times"], archive["rgb"], archive["wrist"], archive["q"], archive["plans"]
                )
            ]
        arms = {}
        for mode in row["modes"]:
            original = endpoint(args.original / "native" / (stem + "_" + mode + ".npz"))
            replay = endpoint(args.root / "native" / (key + "__" + mode + ".npz"))
            arms[NAMES[mode]] = dict(original=original, replay=replay)
        cards.append(dict(task=row["task"], init=row["init"], reason=row["reason"],
                          fork=case["common_physical_fork"], queries=queries, arms=arms,
                          original_first=row["first_early_command"]))
    html = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shared motor inputs before a learned action boundary</title><style>
body{font:16px/1.55 system-ui,sans-serif;background:#f6f6f0;color:#183536;max-width:900px;margin:auto;padding:2em 1em}h1{font-size:clamp(2em,5vw,3.5em);line-height:1.06;letter-spacing:-.045em;margin:0}
p{max-width:74ch}h2{margin-bottom:.2em}small{display:block;color:#45615d}select,input{font:inherit}select{max-width:100%;padding:.45em}section{background:#fff;padding:1em;margin-top:1em;border:1px solid #dce4de}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1em}figure{margin:0}img{width:49%;height:auto}pre{overflow:auto;font-size:.8em}input{width:min(430px,90%)}figcaption{font-weight:600}
@media(max-width:600px){.grid{grid-template-columns:1fr}}
</style><h1>Shared motor inputs before a learned action boundary</h1>
<p>Two controllers receive the same external image, wrist image, and robot state. Each shared replan calls π0.5 once and sends the same physical commands to both simulations. The first different boundary releases the two controllers to act independently.</p>
<label>Paired simulation <select id="pair"></select></label><section><div id="case"></div>
<h2>What the motor saw</h2><label>Shared query <input type="range" id="tick" min="0" value="0"></label><figure id="observation"></figure>
<details><summary>Measured finger joints and complete ten-command motor proposal</summary><pre id="proposal"></pre></details>
</section><section><h2>Where the rollouts ended</h2><div id="ends"></div></section>
<script>const rows=PAYLOAD,select=document.querySelector('#pair'),slider=document.querySelector('#tick');
function img(src,alt){const im=new Image();im.src=src;im.alt=alt;return im}
function node(tag,text){const el=document.createElement(tag);el.textContent=text;return el}
function renderQuery(){const r=rows[+select.value].queries[+slider.value],v=document.querySelector('#observation');v.replaceChildren(img(r.image,'External camera'),img(r.wrist,'Wrist camera'),node('figcaption','Control '+r.t+' · shared query '+(+slider.value+1)));document.querySelector('#proposal').textContent='Finger joints '+JSON.stringify(r.finger_pair)+'\n\n'+r.plan.map((a,i)=>'Δ'+i+'   '+JSON.stringify(a)).join('\n')}
function render(){const r=rows[+select.value];document.querySelector('#case').replaceChildren(node('strong',r.reason==='flag'?'Earlier applied-command mismatch':'Matched control'),node('p',(r.original_first===null?'Original commands matched up to the boundary.':'Original independent simulations first applied different commands at control '+r.original_first+'.')+' '+(r.fork===null?'The clocks kept the same schedule throughout the synchronized replay.':'The synchronized clocks first chose different boundaries at control '+r.fork+'.')));slider.max=r.queries.length-1;slider.value=slider.max;renderQuery();const ends=document.querySelector('#ends');ends.replaceChildren();for(const [label,x] of Object.entries(r.arms)){ends.append(node('h3',label));const grid=node('div','');grid.className='grid';for(const [name,v] of Object.entries(x)){const f=node('figure','');f.append(img(v.image,'Terminal external camera'),img(v.wrist,'Terminal wrist camera'),node('figcaption',(name==='original'?'Original independent run':'Synchronized replay')+' · '+(v.success?'goal reached':'horizon reached')+' at '+v.steps+' controls'));grid.append(f)}ends.append(grid)}}
rows.forEach((r,i)=>select.add(new Option('Task '+r.task+' · '+Object.keys(r.arms).join(' / '),i)));select.onchange=render;slider.oninput=renderQuery;render();</script></html>"""
    out = args.root / "viewer.html"
    tmp = out.with_suffix(".part")
    tmp.write_text(html.replace("PAYLOAD", json.dumps(cards, separators=(",", ":"))))
    tmp.replace(out)


if __name__ == "__main__":
    main()
