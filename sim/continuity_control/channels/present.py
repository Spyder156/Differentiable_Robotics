"""Render the four actual robot trajectories with their simultaneous arm and jaw proposals."""
from io import BytesIO
from pathlib import Path
import base64
import hashlib
import json
import sys

import numpy as np
from PIL import Image

LABEL={"ema_ema":"EMA arm · EMA jaw","raw_ema":"Raw arm · EMA jaw","ema_raw":"EMA arm · raw jaw","raw_raw":"Raw arm · raw jaw"}
MODES=tuple(LABEL)


def report(root,sc,rows):
    lines=["# Do camera bandwidth and actuator type interact?","",
           "The same EMA-trained ACT produced an unfiltered and a smoothed proposal from each real trajectory's own observations. The four arms swapped only the source of the six arm coordinates, the single gripper coordinate, or both. Each motor generated two ten-command plans at every scheduled query. Every previous command in its context was the one actually applied.","",
           "| Arm and jaw sources | Task success, primary | Task success, replication | Held target lift, primary | Held target lift, replication |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for arm in MODES:
        vals=[]
        for m in ("success","held_lift"):
            for t in ("primary","replication"):
                z=sc["totals"][t][arm][m];vals.append(f"{int(z['sum'])}/{z['n']}" if z else "No eligible target")
        lines.append("| "+LABEL[arm]+" | "+" | ".join(vals)+" |")
    for scope,seed in [("primary",11),("replication",22)]:
        rr=[r for r in rows if r["seed"]==seed]
        lines.extend(["",f"## Seed {seed} on {len(rr)} initial states",""])
        lines+=["| Camera sources | Both pads within 20 mm | Target touch | Bilateral grasp | Held lift | Native success |","| --- | ---: | ---: | ---: | ---: | ---: |"]
        for mode in MODES:
            val=sc["totals"][scope][mode]
            chain=[f"{int(val[k]['sum'])}/{val[k]['n']}"if val[k] else "–"for k in ("both_pads_near20","target_touch","target_grasp","held_lift","success")]
            lines.append("| "+LABEL[mode]+" | "+" | ".join(chain)+" |")
        lines.append("")
        for key,label in [("raw_ema minus ema_ema","Substituting only the raw arm"),("ema_raw minus ema_ema","Substituting only the raw jaw"),("raw_raw minus ema_ema","Substituting both channels")]:
            e=sc["paired"][scope][key]["success"];l,h=e["estimate"]["task95"]
            lines.append(f"- {label} gave {e['wins']} paired wins and {e['losses']} losses, with success change {e['estimate']['mean']*100:+.1f} percentage points (95% task-cluster bootstrap {100*l:+.1f} to {100*h:+.1f}).")
        ts=[r["prefix"]["ema_ema vs raw_raw"]for r in rr];arm_first=sum(z["first_arm"] is not None and (z["first_jaw"]is None or z["first_arm"]<z["first_jaw"])for z in ts)
        jaw_first=sum(z["first_jaw"]is not None and(z["first_arm"]is None or z["first_jaw"]<z["first_arm"])for z in ts)
        same_first=sum(z["first_jaw"]is not None and z["first_jaw"]==z["first_arm"]for z in ts)
        jaws=[r["prefix"]["ema_ema vs ema_raw"]for r in rr]
        ee=[z["first_measured_aperture_above_1mm"]-z["first_ee_above_1mm"]for z in ts if z["first_measured_aperture_above_1mm"]is not None and z["first_ee_above_1mm"]is not None]
        pos=[z["first_ee_above_1mm"] for z in ts if z["first_ee_above_1mm"]is not None]
        jaw=[z["first_measured_aperture_above_1mm"] for z in ts if z["first_measured_aperture_above_1mm"]is not None]
        lines+=["",f"The coherent paths separated by more than 1 mm in measured hand position on {len(pos)}/{len(ts)} starts, and in measured finger aperture on {len(jaw)}/{len(ts)}. Among {len(ee)} with both events, the median aperture separation came {np.median(ee):+.1f} ticks after the positional separation." if ee else ""]
        held=[r["modes"]["ema_ema"]["events"]["held_lift"] for r in rr]
        q=sc["totals"][scope]["ema_ema"]
        lines+=["",f"On the coherent raw versus coherent EMA paths, {arm_first} first diverged in the arm alone, {jaw_first} in the jaw alone, and {same_first} in both on the same control. When only the jaw source changed, {sum(z['full_action_trace_equal']for z in jaws)}/{len(rr)} entire applied action sequences remained identical.",
                f"Along the coherent EMA trajectories, the two proposals disagreed on {q['candidate_jaw_disagreements']}/{q['slots']} actually reached gripper slots. The mean absolute difference per translational arm coordinate was {q['native_arm_translation_mae']:.4f} in normalized command units. At queries where the robot was physically touching a named target, {q['target_contact_jaw_flips']}/{10*q['contact_queried']} proposed gripper slots differed, counting each complete ten-slot proposal.",
                "The actuator effects are estimated on all starts. Each channel keeps its assigned camera source across the episode. Once a physical trajectory diverges, both predictions see its changed state and previous command, so even the untouched channel may later issue different values. Finger aperture can also differ because a different arm trajectory touches the object."]
    lines+=["","## Integrity and coverage","",
            f"{sc['trajectories']} trajectories produced {sc['ticks']:,} applied controls and {sc['graded_queries']:,} dual-proposal launches. The {sc['prefix_comparisons']} comparisons shared {sc['prefix_controls']:,} pre-divergence controls. The full camera, measured state, source proposals and applicable terminal fingerprint matched in {sc['prefix_comparisons']-len(sc['mismatches'])}/{sc['prefix_comparisons']} pairs.",
            "The physical target is the movable subject of a placement clause. A held lift requires both fingerpads on that same object while it is 25 mm above its initial height. A drawer-only goal is eligible for overall success even if the target-grasp denominator excludes it. The same simulator returned task success, named geometry and attainment after termination. The actor received only the exterior camera, actual measured state, previous applied command and the normal task instruction. Subjects and contact identities were unavailable during action selection.",
            "All starts cover 12 familiar task identities; the two initial-state IDs were new to these four bandwidth panels. The second motor repeats one of the two initial-state IDs per task. The experiment localizes bandwidth effects inside one learned sensorimotor architecture. A zero-width bootstrap interval on identical paired outcomes describes this finite panel.","",
            "[Open the synchronized native replays](index.html) · [Paired statistics](scores.json) · [Frozen design](protocol.json) · [Coherent reference parity](sentinel.json)."]
    (root/"FINDINGS.md").write_text("\n".join(lines)+"\n")


def render(root):
    sc=json.loads((root/"scores.json").read_text());rows=json.loads((root/"rows.json").read_text())
    report(root,sc,rows);replay=root/"replay";replay.mkdir(exist_ok=True)
    for row in rows:
        imgs=[];lookup={};runs={}
        for m in MODES:
            with np.load(root/"native"/f"{row['key']}_{m}.npz")as b:
                ids=[]
                for image in b["rgb"]:
                    h=image.tobytes()
                    if h not in lookup:
                        buf=BytesIO();Image.fromarray(image).save(buf,"JPEG",quality=80)
                        lookup[h]=len(imgs);imgs.append("data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode())
                    ids.append(lookup[h])
                n=int(b["steps"]);t=np.arange(n);raw=b["raw_plan"][t//10,t%10];ema=b["ema_plan"][t//10,t%10]
                q=row["modes"][m];terms=b["terminals"]
                eef=np.concatenate([b["q"][:,:3],b["end_q"][None,:3]],0)
                runs[m]=dict(image=ids,frames=b["frames"].tolist(),jaw=(b["a"][:,6]>0).astype(int).tolist(),
                             rjaw=(raw[:,6]>0).astype(int).tolist(),ejaw=(ema[:,6]>0).astype(int).tolist(),
                             arm_distance=np.linalg.norm(raw[:,:3]-ema[:,:3],axis=1).round(4).tolist(),rgb=0,
                             eef=np.round(eef*1000).astype(int).tolist(),steps=n,success=int(b["success"]),targets=q["targets"],
                             events=q["events"],task_name=q["task_name"],touch=b["finger"][:,terms].any((1,2)).astype(int).tolist(),
                             grasp=b["grasp"][:,terms].any(1).astype(int).tolist(),held=(b["grasp"][:,terms]&(b["rise"][:,terms]>=.025)).any(1).astype(int).tolist())
        (replay/(row["key"]+".js")).write_text("window.currentTrial="+json.dumps(dict(images=imgs,runs=runs),separators=(",",":"))+";")
    table=[]
    for m in MODES:
        a=sc["totals"]["primary"][m];b=sc["totals"]["replication"][m]
        cells=[f"{int(t[k]['sum'])}/{t[k]['n']}"for k in ("success","held_lift")for t in (a,b)]
        table.append("<tr><td>"+LABEL[m]+"</td>"+"".join("<td>"+c+"</td>"for c in cells)+"</tr>")
    choices="".join(f'<option value="{r["key"]}">{r["suite"]} task {r["task"]} · state {r["init"]} · fit {r["seed"]}</option>'for r in rows)
    controls="".join(f'<option value="{m}">{label}</option>'for m,label in LABEL.items())
    page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Where visual bandwidth changes the robot</title><style>*{box-sizing:border-box}body{margin:0;background:#f6f5ed;color:#233830;font:16px/1.46 system-ui}main{max-width:1060px;margin:auto;padding:36px 22px 70px}h1,h2{font-family:Georgia,serif;font-weight:400;line-height:1.07}h1{font-size:clamp(42px,6vw,68px);max-width:880px}h2{font-size:32px}p{max-width:88ch}th,td{padding:8px 9px;border-bottom:1px solid #bec7b9;text-align:left}table{border-collapse:collapse;width:100%;font-size:.92rem}label{display:grid;font-size:14px}select,button{padding:8px;border:1px solid #8c9c8b;color:#243c31;background:#fff;border-radius:3px}.controls{display:flex;flex-wrap:wrap;align-items:end;gap:12px}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:16px 0}.pair article{min-width:0}.pair img{width:100%;height:clamp(140px,28vw,290px);background:#26392f;object-fit:contain}.pair p{font-size:.85rem}.pair h3{margin:5px 0}.pair svg{display:block;width:100%;background:#e7ebdf}.pair .line{color:#586659}a{color:#205a43}input{width:100%}</style><main><h1>Does fast vision change the arm or the gripper?</h1><p>One frozen ACT produces two plans from each observed state. One uses the current frame, the other its temporal average. Swapping the source of the six arm coordinates and the binary gripper command creates four physical controllers. Each receives the same number of plan calls.</p><h2>Named target acquisition and task completion</h2><table><thead><tr><th>Executed command sources</th><th>Success · seed 11</th><th>Success · seed 22</th><th>Held lift · seed 11</th><th>Held lift · seed 22</th></tr></thead><tbody>TABLE</tbody></table><p>A held lift requires simultaneous contact on both gripper pads while the same named target sits at least 25 mm above its starting height. Its denominator includes placement tasks with movable targets.</p><h2>Replay both candidates on each robot</h2><div class=controls><label>Start<select id=case>CASES</select></label><label>Left<select id=left>ARMS</select></label><label>Right<select id=right>ARMS</select></label><button id=play>Play</button></div><p id=task></p><div class=pair id=pair></div><label>Simulator control<input type=range id=tick min=0 step=1 value=0></label><p id=status></p><p><a href=FINDINGS.md>Results and interpretation</a> · <a href=scores.json>Paired estimates</a> · <a href=protocol.json>Registered design</a> · <a href=../index.html>Other visual continuity experiments</a></p></main><script>const $=s=>document.getElementById(s);$('left').value='ema_ema';$('right').value='raw_ema';let D,epoch=0,timer;function load(){let version=++epoch,s=document.createElement('script');s.src='replay/'+$('case').value+'.js';s.onload=()=>{if(version===epoch){D=window.currentTrial;$('tick').value=0;draw()}s.remove()};document.body.append(s)}const seg=(a,n,color,y)=>a.map((v,k)=>v?'<rect x="'+(k*500/n)+'" y="'+y+'" width="'+(500/n+.1)+'" height="5" fill="'+color+'"/>':'').join('');function draw(){if(!D)return;let names=[$('left').value,$('right').value],t=+$('tick').value;$('tick').max=Math.max(...names.map(n=>D.runs[n].steps));$('pair').replaceChildren();$('task').textContent=D.runs[names[0]].task_name;for(let name of names){let a=D.runs[name],n=a.steps,j=a.frames.findLastIndex(x=>x<=t),u=Math.min(t,n-1),v=Math.min(t,n),c=document.createElement('article'),i=document.createElement('img');i.src=D.images[a.image[j]];i.alt='Real exterior frame at '+a.frames[j];let title=document.createElement('h3');title.textContent=(a.success?'Completed':'Horizon')+' at '+n+' controls';let p=document.createElement('p');p.textContent='Image '+a.frames[j]+' · measured hand xyz (mm): '+a.eef[v].join(', ')+' · raw/EMA translation command difference '+a.arm_distance[u].toFixed(3);let l=document.createElement('p');l.className='line';l.textContent='At '+u+' · raw jaw '+(a.rjaw[u]?'close':'open')+', EMA jaw '+(a.ejaw[u]?'close':'open')+', executed '+(a.jaw[u]?'close':'open')+' · '+(a.held[v]?'held lift':a.grasp[v]?'bilateral grasp':a.touch[v]?'target touch':'no target contact');let g=document.createElement('div');g.innerHTML='<svg viewBox="0 0 500 32">'+seg(a.jaw,n,'#476c88',2)+seg(a.touch,n,'#a97d40',10)+seg(a.grasp,n,'#7b548b',18)+seg(a.held,n,'#488265',26)+'<path stroke="black" d="M '+v*500/n+' 0 v32"/></svg>';let e=document.createElement('p');e.textContent='Rows: gripper close, named target touch, two-pad grasp, held lift. Target: '+(a.targets.join(', ')||'no movable placement subject');c.append(title,i,p,l,g,e);$('pair').append(c)}$('status').textContent='Native control '+t+' / '+$('tick').max}for(let k of ['left','right','tick'])$(k).oninput=draw;$('case').onchange=load;$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='Play'}else{timer=setInterval(()=>{$('tick').value=(+$('tick').value+2)%(+$('tick').max+1);draw()},100);$('play').textContent='Pause'}};load()</script></html>"""
    (root/"index.html").write_text(page.replace("TABLE","".join(table)).replace("CASES",choices).replace("ARMS",controls))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    m={str(p.relative_to(root)):sha(p)for p in sorted(root.rglob("*"))if p.is_file()and "logs"not in p.parts and "__pycache__"not in p.parts and p.name not in ("verified.json","complete")}
    receipt=root/"verified.json";receipt.write_text(json.dumps({"files":m,"native":len(sc["files"]),"prefix_mismatches":len(sc["mismatches"])},indent=2)+"\n")
    (root/"complete").write_text(sha(receipt)+"\n")


if __name__=="__main__":
    render(Path(sys.argv[1]))
