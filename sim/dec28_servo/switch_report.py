"""Native accuracy, composition-specific audits and images for the mixed-action calibration test."""
from itertools import combinations
from pathlib import Path
import json,sys
import numpy as np
from protocol import sha,save
from report import clustered,jpg,jaw
from switch_protocol import ARMS,FAMILIES
from viewer import table

LABEL={'repeat_world':'Repeated calibration · forward planner','mixed_world':'Mixed calibration · forward planner','repeat_direct':'Repeated calibration · direct inverse','mixed_direct':'Mixed calibration · direct inverse','hold':'Hold open','oracle':'Demonstrated path'}


def source_audit(root,proto):
    output={}
    for split in ['train','validation']:
        altered=[];h=0;total=0;equal=0;frequencies=np.zeros((7,7),int);verify=[]
        for r in proto['source']:
            if r['split']!=split:continue
            path=root/'calibration'/(r['key']+'.npz')
            with np.load(path) as f:
                commands=f['commands'];q=f['q'];a=commands[1,:,0];b=commands[1,:,1];h+=1;total+=len(a)
                assert np.array_equal(q[0,:,:4],q[1,:,:4]) and np.array_equal(f['middle_receipts'][0],f['middle_receipts'][1])
                assert np.array_equal(f['raw'][0,:,:2],f['raw'][1,:,:2])
                np.add.at(frequencies,(a,b),1)
                for i in range(7):
                    if a[i]==b[i]:
                        assert np.array_equal(q[0,i],q[1,i]) and f['end_receipts'][0,i]==f['end_receipts'][1,i];equal+=1
                    else:
                        d=1000*np.linalg.norm(q[0,i,-1,:3]-q[1,i,-1,:3]);j=1000*abs(jaw(q[0,i,-1])-jaw(q[1,i,-1]));altered.append([d,j])
                verify.append(sha(path))
        delta=np.array(altered)
        output[split]=dict(histories=h,paths_per_training_condition=total,identical_half_prefixes=total,identical_full_same_actions=equal,counterfactual_switches=len(delta),
                         fwd_preserved_action_frequencies=frequencies.tolist(),realized_switch_differs_over_2mm=int((delta.max(1)>2).sum()),median_switched_vs_repeated_endpoint_mm=np.median(delta,axis=0).tolist(),packet_sha=verify)
    return output


def render(root,rows,stats,pairs,audit,assets):
    fit=json.loads((root/'fit.json').read_text());p=pairs['all']['mixed_world_minus_repeat_world']['hit'];n=len(rows);raw=stats['all']
    rt=lambda k:int(raw[k]['hit']['sum'])
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Can visual dynamics learn action switches?</title><style>body{max-width:1020px;padding:0 1rem;margin:2rem auto;font:16px/1.5 system-ui;color:#203835;background:#faf9f5}h1{font:600 clamp(2.3rem,5vw,3.6rem)/1.05 Georgia,serif}table{border-collapse:collapse;width:100%;font-size:.92rem}th,td{padding:.5rem .6rem;text-align:right;border-bottom:1px solid #c1d0c7}td:first-child,th:first-child{text-align:left}.overflow{overflow:auto}.photos{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.7rem}figure{margin:0}figure img{width:100%;border-radius:3px}figcaption{font-size:.85rem}a{color:#176469}select{margin:.3rem .6rem .6rem 0;max-width:96%}h2{margin-top:2em}</style><main><h1>Can visual dynamics learn what happens when a command changes?</h1>'''
    html+=f'<p>The two source datasets contain the same {fit["per_arm_train_physical_paths"]} eight-tick paths per condition and the same first commands from 42 physical states. One condition repeats its first command. The other introduces all 49 two-command combinations equally. Their future photographs train identically sized predictors. At test, each robot receives the current and desired camera image, its own previous command, and four chances to move.</p>'
    html+=f'<p><b>Physical result.</b> The model trained on mixed commands reached {rt("mixed_world")}/{n} goals. The repeat-trained model reached {rt("repeat_world")}/{n}. The paired difference was {100*p["mean"]:+.1f} percentage points, 95% task interval [{100*p["task95"][0]:+.1f}, {100*p["task95"][1]:+.1f}]. A hit requires hand position and jaw separation both within 5 mm.</p>'
    html+=table(['Camera policy','All hits / 48','Continue / 12','Corner / 12','Reverse / 12','Lift & close / 12','Hand error, mm','Jaw error, mm'],[[LABEL[k],rt(k),*[int(stats[g][k]['hit']['sum'])for g in FAMILIES],f'{raw[k]["ee_mm"]["mean"]:.1f}',f'{raw[k]["jaw_mm"]["mean"]:.1f}']for k in ARMS])
    rv=audit['reversal_motion'];html+=f'<p>Across the twelve reversal demonstrations, the measured hand moved in opposed directions in the first and second half on {rv["opposed_measured"]}/{rv["total"]} cases. {audit["already_within_tolerance"]}/{n} targets were already within tolerance at the start. The desired image specifies an endpoint. Other command sequences can reach it.</p>'
    html+='<h2>Trace one physical trial</h2><label>Task <select id="case"></select></label><label>Desired motion <select id="goal"></select></label><label>Policy <select id="policy"></select></label><label>Elapsed ticks <input type="range" id="tick" min="0" max="4" value="4"><span id="elapsed"></span></label><div class="photos" id="frames"></div><p id="error"></p>'
    html+=f'<h2>Coverage and controls</h2><p>The common seven-dimensional raw-DINO action coordinates came from an earlier source-only calibration. Model fits use RGB and issued commands. Measurements from the simulator enter this report after execution. Training shared {audit["source"]["train"]["identical_half_prefixes"]} exact four-tick branches across conditions. All {n} demonstrated target paths replayed byte-identically in their hand/jaw trace, decision camera frames, and terminal simulator fingerprint. The panel covers six LIBERO-90 and six LIBERO-10 task IDs, each at a single new initialization.</p><p><a href="scores.json">All paired endpoints and uncertainty</a> · <a href="physical_rows.json">Per-trial measurements</a> · <a href="protocol.json">Registered motions, data budgets and target panel</a> · <a href="fit.json">Source validation and model selection</a> · <a href="../index.html">Primary physical goal study</a></p>'
    html+='<script>const C='+json.dumps(list(assets))+';const LAB='+json.dumps(LABEL)+';'+'''const $=n=>document.getElementById(n);let packet=null,serial=0;function opts(n,entries){const s=$(n);s.replaceChildren();for(const [id,name]of entries){let o=document.createElement('option');o.value=id;o.textContent=name;s.append(o)}}opts('case',C.map(x=>[x,x]));opts('policy',Object.entries(LAB));$('policy').value='mixed_world';function load(){const n=++serial;let e=document.createElement('script');e.src='camera/'+$('case').value+'.js';e.onload=()=>{if(n===serial){packet=window.switchCase;opts('goal',Object.keys(packet.goals).map(x=>[x,x.replaceAll('_',' ')]));draw()}e.remove()};document.body.append(e)}function draw(){if(!packet)return;let g=packet.goals[$('goal').value],p=g.arms[$('policy').value],t=+$('tick').value,container=$('frames');container.replaceChildren();for(let [id,name]of [[g.target,'Requested goal'],[p.frames[t],'Actual policy camera'],[g.arms.oracle.frames[t],'Demonstrated reference']]){let f=document.createElement('figure'),im=document.createElement('img'),c=document.createElement('figcaption');im.src=packet.images[id];im.alt=name;c.textContent=name;f.append(im,c);container.append(f)}$('elapsed').textContent=' '+4*t;$('error').textContent='Measured hand error '+p.ee[t].toFixed(1)+' mm · jaw error '+p.jaw[t].toFixed(1)+' mm. Applied primitive sequence ['+p.commands.join(', ')+'].'}$('case').onchange=load;for(let id of ['goal','policy','tick'])$(id).oninput=draw;load();</script></main></html>'''
    (root/'index.html').write_text(html)


def main(root):
    proto=json.loads((root/'protocol.json').read_text());rows=[];shared=[];tasks=[];source=source_audit(root,proto);dst=root/'camera';dst.mkdir(exist_ok=True);rev=[]
    receipts={};target_differences=[]
    for record in proto['cases']:
        name=record['key'];src=root/'native'/(name+'.npz');tasks.append(name)
        with np.load(src)as f:
            receipts[name]=dict(packet=sha(src),initial=f['start_receipt'].tolist());q=f['q'];q0=f['q0'];goalq=f['goal_q'];goal=goalq[:,-1];images=f['rgb'];target_images=f['goal_rgb'];a=f['actions'];oracle=ARMS.index('oracle')
            assert np.array_equal(q[:,oracle],goalq) and np.array_equal(images[:,oracle],target_images) and np.array_equal(f['end_receipts'][:,oracle],f['goal_end_receipts'])
            shared.append(f['shared_prefix_checks']);by_hash={};photos=[];collections={}
            def pic(im):
                import hashlib
                key=hashlib.sha256(im.tobytes()).digest()
                if key not in by_hash:by_hash[key]=len(photos);photos.append(jpg(im))
                return by_hash[key]
            for i,family in enumerate(FAMILIES):
                targets=goal[i];initial_mm=1000*np.linalg.norm(q0[:3]-targets[:3]);initial_jaw=1000*abs(jaw(q0)-jaw(targets));arms={};tframes={}
                first=goalq[i,7,:3]-q0[:3];last=targets[:3]-goalq[i,7,:3];norm=float(np.linalg.norm(first)*np.linalg.norm(last))
                cosine=float(first@last/norm) if norm>1e-12 else None
                if family=='axis_reversal':rev.append(cosine is not None and cosine<0)
                for j,k in enumerate(ARMS):
                    traces=np.vstack([q0,q[i,j,3::4]]);ee=1000*np.linalg.norm(traces[:,:3]-targets[:3],axis=1);ap=1000*np.abs(jaw(traces)-jaw(targets));end=float(ee[-1]);width=float(ap[-1]);delta=images[i,j,-1].astype('i2')-target_images[i,-1].astype('i2')
                    arms[k]=dict(hit=int(end<=5 and width<=5),tight=int(end<=3 and width<=3),loose=int(end<=8 and width<=8),ee_mm=end,jaw_mm=width,mae_rgb=float(abs(delta).mean()),cmds=a[i,j].tolist())
                    tframes[k]=dict(commands=a[i,j].tolist(),ee=np.round(ee,3).tolist(),jaw=np.round(ap,3).tolist(),frames=[pic(im)for im in images[i,j]])
                rows.append(dict(case=name,suite=record['suite'],task=record['task'],goal=family,initial_ee_mm=float(initial_mm),initial_jaw_mm=float(initial_jaw),initial_hit=bool(initial_mm<=5 and initial_jaw<=5),first_second_displacement_cosine=cosine,
                                 oracle_hand_half_mm=[float(1000*np.linalg.norm(first)),float(1000*np.linalg.norm(last))],arms=arms))
                collections[family]=dict(target=pic(target_images[i,-1]),arms=tframes)
            for i,j in combinations(range(len(goal)),2):
                target_differences.append(dict(case=name,goals=[FAMILIES[i],FAMILIES[j]],ee_mm=float(1000*np.linalg.norm(goal[i,:3]-goal[j,:3])),jaw_mm=float(1000*abs(jaw(goal[i])-jaw(goal[j])))))
            (dst/(name+'.js')).write_text('window.switchCase='+json.dumps(dict(goals=collections,images=photos),separators=(',',':'))+';')
    assert len(rows)==48
    stats={};pairs={};fields=('hit','ee_mm','jaw_mm','tight','loose','mae_rgb')
    for g,rr in dict(all=rows,**{k:[r for r in rows if r['goal']==k]for k in FAMILIES}).items():
        stats[g]={k:{m:clustered([r['arms'][k][m] for r in rr],rr)for m in fields}for k in ARMS};pairs[g]={}
        for a,b in [('mixed_world','repeat_world'),('mixed_direct','repeat_direct'),('mixed_world','mixed_direct'),('repeat_world','repeat_direct')]:
            pairs[g][a+'_minus_'+b]={m:clustered([r['arms'][a][m]-r['arms'][b][m]for r in rr],rr)for m in fields}
    audit=dict(source=source,targets=len(rows),native_policy_trajectories=len(rows)*len(ARMS),oracle_replays=len(rows),already_within_tolerance=sum(r['initial_hit']for r in rows),paired_native_receipts=receipts,
               shared_prefix_checks=int(np.sum(shared,axis=0)[0]),nonidentical_shared_prefixes=int(np.sum(shared,axis=0)[1]),reversal_motion=dict(total=len(rev),opposed_measured=int(sum(rev))),goal_separation_within_starts=target_differences)
    save(root/'scores.json',dict(audit=audit,arms=stats,paired=pairs));save(root/'physical_rows.json',rows);render(root,rows,stats,pairs,audit,tasks)
    file_receipts={p.relative_to(root).as_posix():sha(p)for p in sorted(root.rglob('*')) if p.is_file() and 'logs' not in p.relative_to(root).parts and p.name not in ('complete','verified.json') and not p.name.endswith('.pyc')}
    save(root/'verified.json',dict(files=file_receipts,all_source_and_native_groups_verified=True));(root/'complete').write_text(sha(root/'verified.json')+'\n')


if __name__=='__main__':main(Path(sys.argv[1]))
