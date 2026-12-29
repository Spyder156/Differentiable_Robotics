"""Show the actual measured frames and full-state gate computations in a shared source-fit projection."""
import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch

def photo(x):
    stream=io.BytesIO();Image.fromarray(x).save(stream,"WEBP",quality=79,method=2)
    return base64.b64encode(stream.getvalue()).decode()

def compute(root,model,code,out,split="test",panel_features=None,live_option=False):
    sys.path.insert(0,str(code));from gate import Gate,inputs,turn
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    source=dict(np.load(model/"source_features.npz"));test=dict(np.load(panel_features or model/(split+"_features.npz")))
    ck=torch.load(model/"gates.pt",weights_only=True,map_location="cpu");norm=ck["norm"]
    if split=="test":assert set(source["ids"]).isdisjoint(set(test["ids"]))
    src=(source["emission"][source["available"]]-norm['hm'].numpy())/norm['hs'].numpy()
    src=src.reshape(-1,192).astype(float);center=src.mean(0);cov=np.cov(src.T);vals,basis=np.linalg.eigh(cov)
    axes=basis[:,-3:][:,::-1]
    def projection(x):return np.round((np.asarray(x)-center)@axes,4).tolist()
    observed,available=inputs(test,"cpu")
    normalized=(observed[0]-norm["hm"])/norm["hs"];all_surfaces={}
    with torch.no_grad():
        initial=turn(normalized)@norm["ref"]
        for fam,bank in ck["models"].items():
            all_surfaces[fam]={}
            for kind in ("signed","direct"):
                heads=[]
                for params in bank[kind]:
                    head=Gate(kind,norm).eval();head.load_state_dict(params);heads.append(head)
                local=heads[0].surface(*observed)
                if kind=="signed":
                    stage_t=torch.linspace(0,1,9)
                    local=local*(1+.5*heads[0].gain.tanh())+heads[0].bias*stage_t[None,:,None]*heads[0].ref[None,None]
                values=torch.stack([m(*observed)for m in heads])
                all_surfaces[fam][kind]=(local.numpy(),values.numpy())
    raw=normalized.numpy();data={};manifest=json.loads((root/"protocol.json").read_text());lookup={r["id"]:r for r in manifest["rows"]};images={}
    live_errors=[];live_disagreements=0
    for i,ident in enumerate(test["ids"].tolist()):
        case=lookup[ident];lookup_stage={}
        deployed={}
        if live_option:
            for method in ("signed","direct"):
                with np.load(root/"intent/test"/method/(ident+".npz")) as archive:
                    deployed[method]={r["stage"]:r for r in json.loads(str(archive["opportunities"]))}
        for j,stage in enumerate(("early","late")):
            if not test["available"][i,j]:continue
            with np.load(root/split/"exposed"/f"{ident}_{stage}.npz")as history:
                t=int(history['decision']);ix=np.maximum(0,np.arange(len(history['ticks'])-9,len(history['ticks'])))
                frames=[]
                for k in ix:
                    imgs=[]
                    for side in ('rgb','wrist'):
                        image=history[side][k];key=hashlib.sha256(image.tobytes()).hexdigest()[:24]
                        if key not in images:images[key]=photo(image)
                        imgs.append(key)
                    frames.append(dict(tick=int(history['ticks'][k]),jaw=round(float(np.abs(history['q'][k,6:]).sum()*1000),2),
                                       prev=round(float(history['prev'][k,6]),3),image=imgs))
                instr=str(history["instruction"])
            q=2*i+j;fams={}
            for family,layouts in all_surfaces.items():
                fams[family]={}
                for k,(s,v) in layouts.items():
                    fams[family][k]=dict(xyz=projection(s[q]),seed11=float(v[0,q]),ensemble=float(v[:,q].mean()))
                    if live_option:
                        event=deployed[k].get(stage)
                        fams[family][k]["live_reached"]=event is not None
                        if event is not None:
                            live_errors.append(abs(float(v[:,q].mean())-event["utility"]))
                            live_disagreements+=int((float(v[:,q].mean())>0)!=event["trigger"])
            lookup_stage[stage]=dict(frames=frames,original=projection(raw[q]),raw_signed_change=float(initial[q]),families=fams,tick=t)
        data[ident]=dict(task=case["task_name"],mode=case["mode"],layout=case["init"],instruction=case['meta']['instruction'],stages=lookup_stage)
    percent=(vals[-3:][::-1]/sum(vals))*100
    payload=dict(rows=data,images=images,variance=[float(x)for x in percent],model_sha=hashlib.sha256((model/"gates.pt").read_bytes()).hexdigest(),
                 source_cases=len(source["ids"]),target_cases=len(test["ids"]),split=split)
    out.mkdir(parents=True,exist_ok=True)
    template=Path(__file__).with_name("geometry_view.html").read_text()
    labels=dict(act_query="Fresh ACT proposal",reference_retry="Reference-assisted recovery",learned_option="Learned persistent recovery intention")
    options="".join(f'<option value="{fam}">{labels[fam]}</option>' for fam in ck['models'])
    links=""
    if live_option and (out.parent/"scores.json").exists():
        from turn_figure import render
        render(payload,out)
        links='<p><a href="two_real_turns.png">Two measured camera and trajectory examples (PNG)</a> · <a href="two_real_turns.pdf">Paper figure (PDF)</a></p>'
    (out/"index.html").write_text(template.replace("FLAT_FIGURE_LINKS",links).replace("PANEL_SPLIT",split).replace("FAMILY_OPTIONS",options).replace("DATA_INSERT",json.dumps(payload,separators=(",",":")).replace("</","<\\/")))
    (out/"receipt.json").write_text(json.dumps(dict(weights=payload['model_sha'],source_fit_cases=len(source['ids']),panel=split,panel_cases=len(data),unique_photos=len(images),
        live_reached_decisions=len(live_errors),live_decision_disagreements=live_disagreements,max_live_utility_error=max(live_errors,default=None),
        source_pca_variance_pct=payload["variance"],html_sha256=hashlib.sha256((out/"index.html").read_bytes()).hexdigest()),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("native",type=Path);p.add_argument("model",type=Path);p.add_argument("code",type=Path);p.add_argument("out",type=Path);p.add_argument("--split",choices=["source","test"],default="test")
    p.add_argument("--panel-features",type=Path,help="Registered ACT emissions from the common observation path")
    p.add_argument("--live-option",action="store_true",help="Verify displayed scores against every actually reached native option decision")
    a=p.parse_args();compute(a.native,a.model,a.code,a.out,a.split,a.panel_features,a.live_option)
