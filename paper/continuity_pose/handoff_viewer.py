"""Five photographed handoffs showing what the policy did after the privileged acquisition ended."""
import argparse,base64,io,json
from pathlib import Path
from html import escape
import numpy as np
from PIL import Image


def frame(im):
    b=io.BytesIO();Image.fromarray(im).save(b,format="JPEG",quality=85);return base64.b64encode(b.getvalue()).decode()

def film(root):
    d=json.loads((root/"handoff.json").read_text());cards=[]
    for rec in d["rows"]:
        if not rec["held_lift_at_handoff"]:continue
        a=np.load(root/"native"/(rec["case"]+"_pose.npz"));obj=str(rec["target"]);i=a["objects"].tolist().index(obj);h=rec["handoff_tick"]
        color=a["frames"];rgb=a["rgb"];actions=a["applied"];gr=a["grasp"][:,i];held=gr&(a["rise"][:,i]>=.025);last=h+rec["last_held_lift_after_handoff"]
        loss=last+1;open_at=rec["first_open_command_after_handoff"];ends=len(actions)
        T=len(held);flag=lambda x:("open" if actions[min(x,ends-1),6]<0 else "close")
        selected=[("Before handoff",max(0,h-12)),("Handoff",h),("Final held lift",last),("After loss",min(T-1,last+20)),("Episode end",T-1)]
        cells=[]
        for label,t in selected:
            j=int(np.argmin(abs(color-t)));rad=int(color[j])
            cells.append(f'<div><b>{label}</b><img src="data:image/jpeg;base64,{frame(rgb[j])}"><small>Camera {rad}, event {t}<br>{flag(t)} command · '+("held rise" if held[t] else "grasp" if gr[t] else "no bilateral grasp")+'</small></div>')
        after=ends-h
        desc=(f"The first open command came {open_at} controls after the handoff." if open_at is not None else f"ACT issued zero open commands in the remaining {after} controls.")
        losses=np.flatnonzero(~gr[h:])
        reason="Bilateral contact was lost before the first open command." if open_at is not None and len(losses) and int(losses[0])<open_at else ""
        cards.append(f'<article><h2>{escape(str(a["instruction"]))}</h2><p>{escape(obj)} · {escape(rec["case"])}. {desc} {reason} The last ≥25 mm held lift occurred {last-h} controls after handoff. Terminal success {int(a["goal"])}.</p><section>'+''.join(cells)+'</section></article>')
        a.close()
    assert len(cards)==5
    s='<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>What happened after a verified grasp?</title><style>body{max-width:1100px;margin:30px auto;background:#f5f7f3;color:#193838;font:16px/1.48 system-ui;padding:0 14px}article{padding:14px;background:white;border:1px solid #cad8d0;margin-bottom:16px}section{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}img{display:block;width:100%}small{display:block}h2{margin:0;font-size:1.2rem}@media(max-width:700px){section{grid-template-columns:repeat(3,1fr)}}</style></head><body><h1>What happened after a verified grasp?</h1><p>The full-pose intervention acquired and lifted the intended object on five held-out starts. All five were still physically held when control returned to ACT. Each eventually lost bilateral contact, and none achieved even the individual placement clause. Below are all five cases. The camera was archived every 12 native controls; event indicators and commands are sampled on the exact listed event tick. A closed command can coexist with physical loss of the object.</p>'+''.join(cards)+'<p><a href="index.html">All 44 matched runs</a> · <a href="handoff.json">Per-tick handoff measurements</a></p></body></html>'
    (root/"handoff.html").write_text(s)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);film(p.parse_args().root)
