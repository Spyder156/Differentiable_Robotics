"""Show exactly which named predicates failed after the shifted grasp succeeded."""
import argparse,base64,io,json
from html import escape
from pathlib import Path
import numpy as np
from PIL import Image

def first(x):
    a=np.flatnonzero(x);return int(a[0]) if len(a) else None

def jpeg(x):
    f=io.BytesIO();Image.fromarray(x).save(f,format="JPEG",quality=84)
    return base64.b64encode(f.getvalue()).decode()

def run(root):
    d=json.loads((root/"results.json").read_text());detail=[];cards=[]
    for r in d["episodes"]:
        key=r["scene"]+"_"+r["mode"]+"_"+r["layout"]
        with np.load(root/"native"/(key+".npz")) as f:
            names=json.loads(str(f["goal_clauses"]));flags=f["clauses"]
            fields=[dict(predicate=g,initial=bool(flags[0,j]),first_true=first(flags[:,j]),terminal=bool(flags[-1,j])) for j,g in enumerate(names)]
            detail.append(dict(case=key,clauses=fields,goal=r["goal"],lift=r["lift"],place=r["place"]))
            if r["mode"]!="visual" or r["layout"]=="sham" or r["group"]!="heldout":continue
            rgb=f["rgb"];tick=f["frames"];st=[("First held lift",r["first_lift"])]
            for v in fields:
                if v["predicate"][0] in ("in","on") and v["first_true"] is not None:st.append(("First placement",v["first_true"]))
            st.append(("Final state",int(tick[-1])))
            im=[]
            for s,t in st:
                if t is None:continue
                idx=int(np.argmin(abs(tick-t)));im.append(f'<div><strong>{s}</strong><img src="data:image/jpeg;base64,{jpeg(rgb[idx])}"><small>Event {t}, camera {int(tick[idx])}</small></div>')
            states="".join("<li><code>"+escape(" ".join(v["predicate"]))+"</code> — "+("never satisfied" if v["first_true"] is None else f'first true at {v["first_true"]}; '+("true" if v["terminal"] else "false")+" at terminal")+"</li>" for v in fields)
            cards.append(f'<article><h2>{escape(str(f["instruction"]))}</h2><p>Fresh start {r["init"]}, {r["layout"]} 55 mm displacement. Native task success {int(r["goal"])}.</p><section>'+''.join(im)+'</section><ul>'+states+'</ul></article>')
    assert len(detail)==d["n"] and len(cards)==8
    (root/"goal_details.json").write_text(json.dumps(detail,indent=2)+"\n")
    (root/"goals.html").write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>What happened after acquisition?</title><style>body{max-width:1000px;margin:2rem auto;padding:0 1rem;background:#f8f8f4;color:#173635;font:16px/1.5 system-ui}article{border:1px solid #c6d5ce;background:white;padding:1rem;margin:1rem 0}h2{font-size:1.14rem}section{display:flex;gap:1rem}section div{width:30%}img{width:100%;display:block}small{display:block}</style><h1>What happened after acquisition?</h1><p>The camera-registered same-task reference lifted the correct object on all eight displaced starts from four instructions held out of the ACT training set. Both moka-pot tasks completed. Both bowl and both mug placements counted, but the simulator never registered the drawer or microwave as closed. Both books were lifted but neither registered in the back caddy compartment. Every case is shown below, including all failures. The camera is sampled every twelve controls; predicate status is evaluated each tick.</p>'+''.join(cards)+'<p><a href="index.html">Compare every method and direction</a> · <a href="goal_details.json">Official predicates for all 108 episodes</a></p>')

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);run(p.parse_args().root)
