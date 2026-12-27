"""Show actual same-start alternative endpoint images and their measured coordinate errors."""
from html import escape
from pathlib import Path
import json,sys
import numpy as np
from protocol import ARMS,FAMILIES
from viewer import table

LABEL={'raw_euclidean':'DINO, Euclidean','raw_metric':'DINO, calibrated','straight_euclidean':'Straightened, Euclidean',
       'straight_metric':'Straightened, calibrated','uniform':'Uniform selection','physical_oracle':'Best physically available'}


def render(root):
    g=root/'geometry'
    scores=json.loads((g/'endpoint_ranking.json').read_text())
    cases={}
    for r in scores['rows']:
        name=r['case'];goal=r['family'];gidx=FAMILIES.index(goal)
        if name not in cases:cases[name]={}
        with np.load(root/'native'/(name+'.npz')) as f:
            cmds=f['actions']
            def locate(seq):
                for d,donor in enumerate(FAMILIES):
                    if d==gidx:continue
                    for a,arm in enumerate(ARMS):
                        if arm!='oracle' and np.array_equal(cmds[d,a],seq):return donor,arm
                raise KeyError(seq)
            chosen={}
            for m in LABEL:
                if m=='uniform':continue
                row=r[m];donor,arm=locate(row['commands']);chosen[m]=dict(donor=donor,arm=arm,ee=round(row['ee_mm'],1),jaw=round(row['jaw_mm'],1),hit=row['hit'])
        cases[name][goal]=dict(chosen=chosen,available=r['hits_available'],candidates=r['candidates'])
    rows=[]
    for k,label in LABEL.items():
        v=scores['scores'][k];rows.append([label,f'{v["hit"]["sum"]:.1f}' if k=='uniform' else int(v['hit']['sum']),f'{v["ee_mm"]["mean"]:.1f}',f'{v["jaw_mm"]["mean"]:.1f}'])
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Recognizing a reachable endpoint</title><style>body{max-width:1050px;margin:2rem auto;padding:0 1rem;color:#182c2e;background:#f8f8f4;font:16px/1.5 system-ui}h1{font:600 clamp(2.3rem,5vw,3.4rem)/1.05 Georgia}.pictures{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:12px}figure{margin:0}img{width:100%;border-radius:4px}figcaption,small{font-size:.85rem}select{padding:.4rem;margin:0 .7rem .6rem 0}table{border-collapse:collapse}td,th{text-align:right;padding:.4rem .8rem;border-bottom:1px solid #b6c4be}td:first-child,th:first-child{text-align:left}a{color:#205f71}.overflow{overflow:auto}</style><main><h1>Can the camera recognize a reachable endpoint?</h1>'''
    html+=f'<p>For each requested goal, the comparison uses real sixteen-tick trajectories produced for the other four goals from the identical starting state. Demonstrated oracle paths are excluded. Every camera metric sees the same proposed endpoint images. At least one candidate met both 5 mm tolerances for <b>{scores["candidate_sets_with_a_hit"]}/{scores["goals"]} goals</b>. Each library contained {scores["available_paths_range"][0]}–{scores["available_paths_range"][1]} distinct command sequences.</p>'
    html+=table(['Distance used for selection','Hits / 40','Mean hand error, mm','Mean jaw error, mm'],rows)
    html+='<p>Uniform selection is its exact expected result. The physical oracle sees true coordinates and prioritizes a joint hit. Seeing all candidate endpoint photographs is an offline diagnostic. A deployed robot has to choose its command before seeing those photographs.</p><h2>Inspect all forty goals</h2><div><label>Native history <select id="history"></select></label><label>Goal movement <select id="goal"></select></label><label>Camera <select id="camera"><option value="raw">DINO</option><option value="straight">Straightened</option></select></label></div><p id="availability"></p><div class="pictures" id="photos"></div><p><a href="endpoint_protocol.json">Frozen comparison</a> · <a href="endpoint_ranking.json">All choices, coordinate errors, measured paths and paired task intervals</a> · <a href="index.html">Camera trajectories</a></p>'
    html+='<script>const C='+json.dumps(cases)+';'+'''const $=k=>document.getElementById(k);function fill(id,values){const e=$(id);e.replaceChildren();values.forEach(x=>{let o=document.createElement('option');o.value=x;o.textContent=x;e.append(o)})}let cap=null,version=0;fill('history',Object.keys(C));function load(){let tag=++version;const s=document.createElement('script');s.src='../viewer_cases/'+$('history').value+'.js';s.onload=()=>{if(tag===version){cap=window.servoCase;fill('goal',Object.keys(C[$('history').value]));draw()}s.remove()};document.body.append(s)}function draw(){if(!cap)return;const g=$('goal').value,c=$('camera').value,s=C[$('history').value][g],el=$('photos');el.replaceChildren();$('availability').textContent=s.available+' of '+s.candidates+' available paths reached the goal within 5 mm in both coordinates.';function frame(id,title){let f=document.createElement('figure'),im=document.createElement('img'),cp=document.createElement('figcaption');im.src=cap.images[id];im.alt=title;cp.textContent=title;f.append(im,cp);el.append(f)}frame(cap.goals[g].target,'Requested goal image');for(const [m,n]of [[c+'_euclidean','Euclidean'],[c+'_metric','Calibrated'],['physical_oracle','Best physically available']]){const r=s.chosen[m],id=cap.goals[r.donor].arms[r.arm].frames[4];frame(id,n+' · hand '+r.ee+' mm · jaw '+r.jaw+' mm')}}$('history').onchange=load;$('goal').onchange=draw;$('camera').onchange=draw;load();</script></main></html>'''
    (g/'endpoints.html').write_text(html)


if __name__=='__main__':render(Path(sys.argv[1]))
