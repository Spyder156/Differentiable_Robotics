"""Publish all paired terminal results and genuine camera sequences after the final model locks."""
import argparse
import hashlib
import io
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from motion_reader import record as motion_record
from gate_contact import score as score_gate_contact
from preview import capture as capture_examples

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def quantile_ci(diff,tasks):
    groups=sorted(set(tasks));means=np.asarray([np.mean([v for v,g in zip(diff,tasks)if g==group])for group in groups])
    boot=np.random.default_rng(397).choice(means,(10000,len(groups)),replace=True).mean(1)
    return [float(x)for x in np.quantile(boot,[.025,.975])]

def facts(path):
    with np.load(path)as a:
        t=int(a['truth_target']);rise=a['truth_rise'][:,t];grasp=a['truth_grasp'][:,t];touch=a['truth_touch'][:,t]
        clauses=a['truth_clauses'].astype(bool)
        assert clauses.shape[0]==int(a['steps'])+1 and bool(clauses[-1].all())==bool(a['success'])
        return dict(success=int(a['success']),touch=int(touch.any()),grasp=int(grasp.any()),lift25=int((grasp&(rise>.025)).any()),
                steps=int(a['steps']),calls=len(a['launch']),fork=int(a['fork']),front=a['front_hash'].astype(str),
                physics=a['physics'].astype(str),q=a['q_hash'].astype(str),wrist=a['wrist_hash'].astype(str),
                applied=a['a'],initial=str(a['initial']),initial_clauses=clauses[0].tolist(),final_clauses=clauses[-1].tolist())

def strip(path,out,anchor,terminal):
    with np.load(path)as a:
        frames=a['frames'];imgs=a['rgb'];wrist=a['wrist'];q=a['q'];selected=[max(0,anchor-8),anchor,anchor+16,anchor+40,anchor+80,terminal]
        canvas=Image.new("RGB",(6*132,187),"#15242a");draw=ImageDraw.Draw(canvas)
        for j,t in enumerate(selected):
            i=int(np.argmin(abs(frames-min(t,int(frames[-1])))));tick=int(frames[i]);im=Image.fromarray(imgs[i]).resize((128,128))
            canvas.paste(im,(j*132,0));wi=Image.fromarray(wrist[i]).resize((42,42));canvas.paste(wi,(j*132+85,84))
            jaw=float(np.abs(q[min(tick,len(q)-1),6:8]).sum()*1000)
            draw.text((j*132+3,133),f"tick {tick}",fill="#d3e9e8");draw.text((j*132+3,150),f"jaw {jaw:.0f} mm",fill="#a7c5c2")
            if j==5:draw.text((j*132+3,165),"terminal",fill="#ffa967")
        canvas.save(out,"WEBP",quality=86,method=4)

def report(root):
    locks=[root/"intent/models/weights_lock.json",root/"intent/gates/weights_lock.json",root.parent/"model/gates/decision_lock.json"]
    # An externally identified target readout lock may use a different declared filename.
    assert all(x.exists()for x in locks[:2])
    proto=json.loads((root/"protocol.json").read_text());spec=json.loads((root/"intent/protocol.json").read_text())
    target={r['id']:r for r in proto['rows']if r['split']=='test'};rows=[];primary=set(spec['target'])
    positives={r["id"].split("_i")[0] for r in json.loads((root/"intent/models/option11.json").read_text())["dataset"]}
    definition_file=root/"intent/goal_components.json"
    definitions=json.loads(definition_file.read_text()) if definition_file.exists() else {}
    out=root/"intent/presentation";out.mkdir(exist_ok=True);media=out/"frames";media.mkdir(exist_ok=True)
    movies=out/"motion";movies.mkdir(exist_ok=True)
    names=["carry","early_refresh","late_refresh","early_retry","late_retry","early_active","late_active","signed","direct"]
    def path(rid,n):
        return root/"test/sealed"/f"{rid}_{n}.npz" if n in names[:5] else root/"intent/test"/n/(rid+".npz")
    for rid in spec['target']:
        c=target[rid];f={n:facts(path(rid,n))for n in names};base=f["carry"]
        case=dict(id=rid,task=c['task_name'],instruction=c['meta']['instruction'],target_object=c['meta']['object'],
                  mode=c['mode'],layout=c['init'],exposed_task=not c['meta']['heldout'],positive_instruction=c["task_name"]in positives,suite=c['meta']['suite'],outcomes={})
        for name,v in f.items():
            cutoff=v['fork'] if v['fork']>=0 else min(v['steps'],base['steps'])
            dif={k:int(np.sum(v[k][:cutoff+1]!=base[k][:cutoff+1]))for k in ("front","physics","q","wrist")}
            dif['actions']=int(np.sum(np.any(v['applied'][:cutoff]!=base['applied'][:cutoff],axis=-1)))
            case['outcomes'][name]={**{k:v[k]for k in ("success","touch","grasp","lift25","steps","calls","fork")},"initial_match":v['initial']==base['initial'],"common_prefix_discrepancies":dif}
            if definitions:
                assert len(v['final_clauses'])==len(definitions[c['task_name']]['condition_order'])
                case['outcomes'][name].update(initial_clauses=v['initial_clauses'],final_clauses=v['final_clauses'])
            case['outcomes'][name]['playback']=motion_record(path(rid,name), movies/(rid+'_'+name+'.webp'))
        rows.append(case)
    subsets=[("all",rows),("six_source_instructions",[r for r in rows if r["exposed_task"]]),
             ("four_actually_taught",[r for r in rows if r["positive_instruction"]]),
             ("two_enrolled_without_positive",[r for r in rows if r["exposed_task"]and not r["positive_instruction"]]),
             ("three_additional_instructions",[r for r in rows if not r["exposed_task"]]),
             ("short_suite",[r for r in rows if r["suite"]!="10"]),("long_suite",[r for r in rows if r["suite"]=="10"])]
    for mode in sorted({r['mode'] for r in rows}):
        subsets.append((f"condition_{mode}",[r for r in rows if r["mode"]==mode]))
    for task in sorted({r['task'] for r in rows}):
        subsets.append((f"instruction_{task}",[r for r in rows if r["task"]==task]))
    summary={}
    for name in names:
        for group,sub in subsets:
            summary.setdefault(name,{})[group]={k:sum(r['outcomes'][name][k]for r in sub)for k in ('success','touch','grasp','lift25','calls','steps')}
            summary[name][group]['n']=len(sub)
    pairs={}
    for a,b in (('early_active','early_refresh'),('late_active','late_refresh'),('early_active','early_retry'),('late_active','late_retry'),('signed','direct'),('signed','carry'),('direct','carry')):
        d=np.array([r['outcomes'][a]['success']-r['outcomes'][b]['success']for r in rows])
        pairs[a+'__'+b]=dict(gain=int((d>0).sum()),loss=int((d<0).sum()),ties=int((d==0).sum()),delta=float(d.mean()),task_cluster_95=quantile_ci(d,[r['task']for r in rows]))
    # Select a physically legible record for each outcome class; aggregate counts above include all 90.
    examples=[]
    keys=[('option_rescues',lambda x:x['early_active']['success']>x['carry']['success']),
          ('option_harms',lambda x:x['early_active']['success']<x['carry']['success']),
          ('reference_only',lambda x:x['early_retry']['success']>max(x['early_active']['success'],x['early_refresh']['success'],x['carry']['success'])),
          ('clock_difference',lambda x:x['signed']['success']!=x['direct']['success']),
          ('all_succeed',lambda x:all(v['success']for v in x.values())),
          ('all_fail',lambda x:not any(v['success']for v in x.values()))]
    used=set()
    for label,pattern in keys:
        eligible=sorted([r for r in rows if pattern(r['outcomes'])and r['id']not in used],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
        if not eligible:continue
        r=eligible[0];rid=r['id'];used.add(rid);examples.append(dict(label=label,id=rid,modes=names))
    # Store actual images for every registered start, including ties and failures.
    for r in rows:
        rid=r["id"]
        with np.load(path(rid,"carry"))as f:anchor=max(0,int(f["early"]))
        for name in names:
            output=media/(rid+"_"+name+".webp")
            if not output.exists():strip(path(rid,name),output,anchor,r["outcomes"][name]["steps"])
    extras={}
    for name in ("chance_results","motor_drift","teacher_forced","reflex_results"):
        doc=root/"intent"/(name+".json")
        if doc.exists():
            extra=json.loads(doc.read_text())
            extras[name]=extra.get("summary",extra.get("methods",{}))
            if name=="chance_results":
                extras["oracle"]=extra["unconstrained_oracle"];extras["fixed_winner"]=extra["source_fixed"];extras["fixed_winner_goals"]=extra["source_selected_fixed_target"]
            if name=="reflex_results":
                rr=extra["rows"];assert len(rr)==45
                scores={key:{field:sum(case[key][field] for case in rr.values()) for field in ("success","lift25","queries")}
                        for key in ("carry","late_refresh","late_reflex","late_active")}
                details={}
                ref_media=out/"reflex_frames";ref_media.mkdir(exist_ok=True)
                for rid,case in rr.items():
                    details[rid]={k:int(v["success"]) for k,v in case.items()}
                    for key in ("late_reflex","late_active"):
                        output=ref_media/(rid+"_"+key+".webp")
                        if not output.exists():
                            strip(root/"intent/test"/key/(rid+".npz"),output,max(0,case[key]["fork"]),case[key]["steps"])
                extras["reflex_detail"]={"scores":scores,"case_outcomes":details}
                shutil.copy2(doc,out/doc.name)
    camera_use=root/"intent/camera_use.json"
    if camera_use.exists():
        extras["camera_use"]=json.loads(camera_use.read_text())["windows"]
        for filename in ("camera_use.json","camera_use_protocol.json","camera_use_rows.json"):
            shutil.copy2(root/"intent"/filename,out/filename)
    reacquired=root/"test_reacquisition.json"
    if reacquired.exists():
        extras["reacquisition"]=json.loads(reacquired.read_text())["summary"]
        shutil.copy2(reacquired,out/"reacquisition.json")
    if definitions:
        extras["goal_components"]=definitions
        shutil.copy2(definition_file,out/"goal_components.json")
    extras["gate_contact"]=score_gate_contact(root)
    shutil.copy2(root/"intent/gate_contact.json",out/"gate_contact.json")
    lookup=root/"intent/instruction_lookup.json"
    if lookup.exists():
        extras["instruction_lookup"]=json.loads(lookup.read_text())["summary"]
        shutil.copy2(lookup,out/lookup.name)
        shutil.copy2(root/"intent/instruction_lookup_lock.json",out/"instruction_lookup_lock.json")
    data=dict(extras=extras,total=len(rows),protocol=sha(root/'intent/protocol.json'),weight_locks=[sha(p)for p in locks[:2]],summary=summary,pairs=pairs,examples=examples,rows=rows)
    (out/'scores.json').write_text(json.dumps(data,indent=2)+"\n")
    figure=Path(__file__).parent/"option_pipeline.dot"
    for fmt in ("png","pdf"):
        subprocess.run(["dot","-T"+fmt,"-Gdpi=125",str(figure),"-o",str(out/("option_pipeline."+fmt))],check=True)
    template=(Path(__file__).parent/"intent_view.html").read_text()
    player=(Path(__file__).parent/"motion_reader.html").read_text()
    (out/'index.html').write_text(template.replace('MOTION_PLAYER_INSERT',player).replace('DATA_INSERT',json.dumps(data).replace('</','<\\/')))
    capture_examples(out)
    print(out/'index.html')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
