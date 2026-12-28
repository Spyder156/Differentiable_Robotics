"""Render the complete prospective gripper-control runs with true native event timing."""
import argparse,base64,io,json
from collections import defaultdict
from html import escape
from pathlib import Path
import numpy as np
from PIL import Image


def table(h,rs):
    return "<table><thead><tr>"+"".join("<th>"+escape(x)+"</th>" for x in h)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in row)+"</tr>" for row in rs)+"</tbody></table>"


def spans(mask):
    e=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return [[int(a),int(b)] for a,b in zip(e[::2],e[1::2])]


def main(r):
    d=json.loads((r/"results.json").read_text());p=json.loads((r/"protocol.json").read_text())
    cohorts={"familiar":"5 familiar placements","withheld10":"10 long instructions","unseen90":"2 additional unseen instructions","all_heldout":"12 withheld instructions"}
    names={"parent":"Original ACT","bce":"Gripper state classification","event":"Conditional gripper transition"}
    metrics=("n","goal","place","grasp","lift","wrong_grasp","switches","calls")
    tt=table(["Group","Controller","Trials","Goals","Placement","Target grasp","Held lift","Distractor grasp","Gripper switches","ACT queries"],[
      [label,names[m],*[d["totals"][g+"/"+m][k] for k in metrics]] for g,label in cohorts.items() if g!="all_heldout" for m in p["variants"]])
    contrasts=table(["Group","Paired comparison","Threshold grasp gains/losses","Goal gains/losses"],[
        [cohorts[g],names[l]+" vs "+names[rr],*[str(v[0])+" / "+str(v[1]) for v in
            [d["outcome_switches"][l+"_vs_"+rr+"/"+g][k] for k in ("grasp","goal")]]]
        for g in ("familiar","all_heldout") for l,rr in (("event","parent"),("event","bce"),("bce","parent"))])
    clips=defaultdict(dict)
    for x in d["rows"]:
        with np.load(r/"native"/(x["key"]+".npz"),allow_pickle=False) as f:
            imgs=[]
            for fr in f["rgb"]:
                b=io.BytesIO();Image.fromarray(fr).save(b,format="JPEG",quality=72);imgs.append(base64.b64encode(b.getvalue()).decode())
            subject=f["terminals"];gr=f["grasp"][:,subject];lift=gr&(f["rise"][:,subject]>=.025)
            case=f'{x["suite"]}/{x["task"]}'
            clips[case][x["mode"]]=dict(rgb=imgs,fr=f["frames"].tolist(),n=x["steps"],goal=x["goal"],name=str(f["instruction"]),
                target_poses=[str(f["objects"][i]) for i in subject],ev=[spans(f["applied"][:,6]>.5),spans(f["finger"][:,subject].any((1,2))),spans(gr.any(1)),spans(lift.any(1))],calls=f["calls"].tolist())
    groups=d["totals"];intro=[]
    for g in ("familiar","all_heldout"):
        n=groups[g+"/parent"]["n"]
        intro.append(f"{cohorts[g]}: "+"; ".join(f"{names[m]} {groups[g+'/'+m]['goal']}/{n} goals and {groups[g+'/'+m]['grasp']}/{n} target grasps" for m in p["variants"])+".")
    name="Do source-trained gripper transitions improve acquisition?"
    html=f"""<!doctype html><meta charset="utf-8"><title>{name}</title><style>body{{max-width:1050px;margin:3rem auto;padding:0 1rem;font:16px/1.5 system-ui;color:#1a3237;background:#fafbf9}}h1,h2{{line-height:1.16}}table{{font-size:14px;line-height:1.3;border-collapse:collapse;width:100%;margin:1.3rem 0}}td,th{{text-align:left;vertical-align:bottom;border-bottom:1px solid #d1d8d1;padding:.45rem}}th{{background:#eef2ee}}.strip{{display:grid;grid-template-columns:repeat(3,1fr);gap:.7rem}}img{{width:100%;max-width:280px}}.ev{{min-height:3.4em}}select{{max-width:100%;font:inherit}}input{{width:66%}}a{{color:#216358}}</style><h1>{name}</h1><p>{" ".join(intro)}</p>
    <p>The same frozen, goal-conditioned ACT planned twenty seven-coordinate controls every ten ticks. Two alternative learned heads could change only the binary gripper command. Each received the current instruction-conditioned 192-dimensional ACT sensor vector, measured robot state, previous applied action, unmodified nominal ACT control and within-chunk age. Simulator object labels were recorded privately and retrieved once the episode ended.</p>{tt}
    <h2>Compare native camera recordings</h2><select id="task"></select><p><input id="t" type="range" min="0" step="1" value="0"> <b id="tick"></b></p><section id="views" class="strip"></section><p>Episodes freeze on their actual terminal frame. The strip labels report the simulator event at the selected control. A held lift requires true bilateral target grasp plus at least 25 mm of object rise.</p>
    <h2>Why demonstration accuracy can be misleading</h2><p>A one-tick echo of the preceding <em>expert</em> gripper command scored .964 macro transition F1 on the same 131 validation demonstrations with a ±2-control matching tolerance. The state and event heads scored .944 and .956. An echo given its own outputs from an open reset never initiates closure. This sanity check identifies a limitation of that validation metric. It does not establish that either trained head implements the echo rule. <a href="teacher_echo.json">Echo control</a></p><h2>Matched intervention</h2>{contrasts}<p>{d["strict_comparator_prefixes"]}/51 matched policy pairs reproduced the physical state and camera reset, robot and object prefixes through the first different command, and an identical six-coordinate arm command at that tick. Following a change, the ACT continues to react to the robot and its own actual gripper command. Each arm's native ACT call count is recorded separately.</p><p>Seventeen instructions each contributed one prospective native initialization (27) and one frozen ACT fit. The twelve withheld names had been examined at different physical starts when this roster was chosen. The thresholds were selected on 131 familiar source validation demonstrations. A result on this roster is preliminary.</p>
    <p><a href="results.json">Full paired results</a> · <a href="protocol.json">Native protocol</a> · <a href="fit.json">Source-only validation</a></p>"""
    js="""<script>const cases=DATA,labels={parent:'Original ACT',bce:'State classification',event:'Conditional transition'},sel=document.querySelector('#task'),s=document.querySelector('#t'),modes=['parent','bce','event'];for(const [k,r] of Object.entries(cases))sel.add(new Option(k+' · '+r.parent.name,k));function paint(reset){let a=cases[sel.value];if(reset){s.value=0;s.max=Math.max(...modes.map(m=>a[m].n))}let t=+s.value;document.querySelector('#tick').textContent='Tick '+t+' / '+s.max;const out=document.querySelector('#views');out.replaceChildren();for(const m of modes){let r=a[m],tt=Math.min(r.n,t),j=0;while(j+1<r.fr.length&&r.fr[j+1]<=tt)j++;const box=document.createElement('article'),h=document.createElement('h3'),im=new Image(),p=document.createElement('p');h.textContent=labels[m];im.src='data:image/jpeg;base64,'+r.rgb[j];let tag=['Closing commanded','Target finger contact','Two-pad grasp','Target held lift'];p.className='ev';let tri=tag.filter((_,i)=>r.ev[i].some(([a,b])=>a<=tt&&tt<b));p.textContent=(tt==r.n?(r.goal?'Goal reached. ':'Timed out. '):'')+(tri.join(' · ')||'No recorded acquisition event.');box.append(h,im,p);out.appendChild(box)}}sel.onchange=()=>paint(true);s.oninput=()=>paint(false);paint(true);</script>"""
    (r/"index.html").write_text(html+js.replace("DATA",json.dumps(clips,separators=(",",":")),1))


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path);main(a.parse_args().root)
