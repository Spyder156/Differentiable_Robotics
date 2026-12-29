"""Independently reconstruct native acquisition pairs, predictions and exact-time sensitivity."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

METRICS=('visual_turn','mixed_turn','visual_velocity','mixed_velocity','visual_bend','mixed_bend','kinematics')
ARMS=('causal','bidi')
FOLDS=('held_out_instruction','held_out_instruction_and_object')

def load(path):return json.loads(path.read_text())
def write(path,data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    tmp.replace(path)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def normalize(vector):return vector/max(float(np.sqrt(vector@vector)),1e-10)
def quant(xs):return list(map(float,np.quantile(xs,[.1,.5,.9]))) if len(xs) else []

def query_features(tape,i):
    out={}
    for stream,matrix in [('visual',tape['visual']),('mixed',tape['mixed'])]:
        endpoints=matrix[i-2:i+1].astype('d')
        u,v=[normalize(x) for x in (endpoints[1]-endpoints[0],endpoints[2]-endpoints[1])]
        angular=v-u
        out[stream+'_turn']=normalize(angular)
        out[stream+'_velocity']=v
        out[stream+'_bend']=np.array([np.sqrt(angular@angular)])
    out['kinematics']=tape['motion'][i-2:i].reshape(-1)
    return out

def physical(tape,tick):
    mask=tape['targets']
    if len(mask):
        grasp=tape['grasp'][tick,mask]
        rises=tape['rise'][tick,mask]
        return dict(targets=[dict(name=str(tape['objects'][t]),grasp=bool(g),rise_mm=round(1000*float(z),2),held=bool(g and z>=.025)) for t,g,z in zip(mask,grasp,rises)],held=bool(tape['held'][tick]))
    return dict(targets=[],held=False)

def load_tape(path,record):
    with np.load(path) as f:
        calls=f['launch'];steps=int(f['steps'])
        assert np.array_equal(calls,np.arange(0,steps,10))
        q=f['q'][calls].astype('d');space=q[:,:3];jaw=np.abs(q[:,6:]).sum(1)
        motion=np.column_stack((np.diff(space,axis=0)/.05,np.diff(jaw)/.02))
        targets=f['terminals'];grasp=f['grasp'];rise=f['rise'];assert len(grasp)==steps+1==len(rise)
        return dict(**record,task_text=str(f['task_name']),success=bool(f['success']),calls=calls,
                    visual=f['z'][calls],mixed=f['memory'][:,-1],motion=motion,held=(grasp[:,targets]&(rise[:,targets]>=.025)).any(1),
                    targets=targets,grasp=grasp,rise=rise,objects=f['objects'],frames=f['frames'])

def sprite(tape,data,when,atlas,offset):
    slots=[]
    for j,t in enumerate(when):
        # The last archived actual image at or before the query avoids revealing its outcome early.
        idx=np.flatnonzero(tape['frames']<=t)[-1];recorded=int(tape['frames'][idx])
        atlas.paste(Image.fromarray(data[idx]),(128*j,offset))
        slots.append(dict(tick=int(t),frame_tick=recorded,at_query=physical(tape,t),in_frame=physical(tape,recorded)))
    return slots

def make_pair(tape,root):
    if not len(tape['targets']):return None,'no_named_target'
    hits=np.flatnonzero(tape['held'])
    if not len(hits):return None,'no_held_lift'
    first=int(hits[0]);query=[i for i,t in enumerate(tape['calls']) if t>=first]
    if not query or not tape['held'][tape['calls'][query[0]]]:return None,'no_supported_query'
    event=query[0];eligible=[i for i,t in enumerate(tape['calls']) if i>=2 and t<=first-10]
    if event<2 or not eligible:return None,'no_eligible_control'
    actual=query_features(tape,event)
    dist=lambda i:float(np.linalg.norm(tape['motion'][i-2:i].ravel()-actual['kinematics']))
    control=min(eligible,key=lambda i:(dist(i),i));baseline=query_features(tape,control)
    dx=(actual['kinematics']-baseline['kinematics']).reshape(2,4)
    event_tick=int(tape['calls'][event]);held=tape['targets'][tape['grasp'][event_tick,tape['targets']]&(tape['rise'][event_tick,tape['targets']]>=.025)]
    target_names=sorted(set(re.sub(r'_\d+$','',str(tape['objects'][t])) for t in held))
    art=Image.new('RGB',(384,256));stem=tape['path'].stem
    with np.load(tape['path']) as f:
        observed=f['rgb'];assert observed.shape[1:]==(128,128,3)
        neg=sprite(tape,observed,tape['calls'][control-2:control+1],art,0)
        pos=sprite(tape,observed,tape['calls'][event-2:event+1],art,128)
    art.save(root/'frames'/(stem+'.webp'),lossless=True)
    record=dict(id=stem,task=tape['task'],instruction=tape['task_text'],actor=tape['actor'],seed=tape['seed'],start=tape['start'],goals=target_names,
                success=tape['success'],first_lift=first,matched_count=len(eligible),control=neg,event=pos,
                hand_mm=float(50*np.linalg.norm(dx[:,:3])),jaw_mm=float(20*np.linalg.norm(dx[:,3])),match_distance=dist(control),
                motion_event=actual['kinematics'].reshape(2,4).tolist(),motion_control=baseline['kinematics'].reshape(2,4).tolist(),eligible_candidate_times=[int(tape['calls'][i]) for i in eligible])
    return dict(meta=record,event=actual,control=baseline), 'eligible'

def average_gallery(source):
    by_task=defaultdict(list)
    for v in source:by_task[v['meta']['task']].append(v)
    center={}
    for metric in METRICS:
        task_votes=[np.mean([row['event'][metric]-row['control'][metric] for row in group],axis=0) for group in by_task.values()]
        center[metric]=normalize(np.mean(task_votes,axis=0))
    return center

def margins(center,a,b):
    out={}
    for k in METRICS:
        margin=float(np.sum(center[k]*(a[k]-b[k])));correct=.5 if abs(margin)<=1e-12 else float(margin>0)
        out[k]=dict(margin=margin,correct=correct)
    return out

def macro(rows):
    tasks=sorted({k for k,_ in rows});by_task={k:{m:[] for m in METRICS} for k in tasks}
    for task,scores in rows:
        for metric in METRICS:by_task[task][metric].append(scores[metric]['correct'])
    if not tasks:return dict(pairs=0,tasks=0)
    samples=np.random.default_rng(1091).integers(len(tasks),size=(10000,len(tasks)))
    per_metric={}
    for key in METRICS:
        vec=np.array([np.mean(by_task[t][key]) for t in tasks])
        per_metric[key]=dict(rate=float(vec.mean()),ci=np.quantile(vec[samples].mean(1),[.025,.975]).tolist())
    diff=np.array([np.mean(by_task[t]['mixed_turn'])-np.mean(by_task[t]['visual_turn']) for t in tasks])
    return dict(pairs=len(rows),tasks=len(tasks),rates=per_metric,paired_mixed_minus_raw=dict(delta=float(diff.mean()),ci=np.quantile(diff[samples].mean(1),[.025,.975]).tolist()))

def run(base):
    original=base/'turn_transfer';root=original/'reader';(root/'frames').mkdir(parents=True,exist_ok=True)
    manifest=load(original/'source_digests.json');official=load(original/'scores.json')
    original_cases={(r['actor'],r['seed'],r['task'],r['start']):r for r in load(original/'cases.json')}
    original_preds={k:{(r['seed'],r['task'],r['start']):r for r in arr} for k,arr in load(original/'predictions.json').items()}
    tapes={};items=[];status=Counter();texts=defaultdict(set);differences=[]
    for fn,expected in sorted(manifest.items()):
        p=base/'actor/native'/fn;assert digest(p)==expected
        match=re.fullmatch(r'(spatial|object|goal)_t(\d+)_i(\d+)_(causal|bidi)_(\d+)\.npz',fn);assert match,fn
        suite,t,i,a,s=match.groups();task=suite+'/'+str(int(t));start,seed=int(i),int(s)
        e=load_tape(p,dict(path=p,task=task,actor=a,seed=seed,start=start));tapes[a,seed,task,start]=e;texts[e['task_text']].add(task)
        pair,reason=make_pair(e,root);status[a+'/'+reason]+=1
        if pair is None:continue
        m=pair['meta'];ref=original_cases[a,seed,task,start]
        assert [m['event'][-1]['tick'],m['control'][-1]['tick'],m['first_lift'],m['goals']]==[ref['event_tick'],ref['control_tick'],ref['first_lift_tick'],ref['objects']]
        differences.extend([abs(m['hand_mm']-ref['hand_change_difference_mm']),abs(m['jaw_mm']-ref['jaw_change_difference_mm']),abs(m['match_distance']-ref['match_distance'])])
        items.append(pair)
    assert dict(status)==official['eligibility'] and max(differences)<1e-8
    assert len(tapes)==360 and len(texts)==30 and all(len(s)==1 for s in texts.values())
    groups={};max_diff=0;checks=0;stage_stats={}
    for actor in ARMS:
        cohort=[x for x in items if x['meta']['actor']==actor]
        stage_stats[actor]=dict(cases=len(cohort),hand_mm_q10_median_q90=quant([v['meta']['hand_mm'] for v in cohort]),jaw_mm_q10_median_q90=quant([v['meta']['jaw_mm'] for v in cohort]),time_difference_ticks_q10_median_q90=quant([v['meta']['event'][-1]['tick']-v['meta']['control'][-1]['tick'] for v in cohort]),availability=dict((k.split('/')[1],n) for k,n in status.items() if k.startswith(actor+'/')))
        for fold in FOLDS:
            label=actor+'/'+fold;cache={};original_rows=[];sync_rows=[];original_supported=[];physical_residual=[];sync_reasons=Counter()
            for pair in cohort:
                m=pair['meta'];seed,task,start=m['seed'],m['task'],m['start'];key=(seed,task,tuple(m['goals']) if fold==FOLDS[1] else ())
                if key not in cache:
                    gallery=[v for v in cohort if v['meta']['seed']==seed and v['meta']['task']!=task and not(set(key[-1])&set(v['meta']['goals']))]
                    task_names=sorted({x['meta']['task'] for x in gallery})
                    assert task not in task_names and all(x['meta']['instruction']!=m['instruction'] for x in gallery)
                    cache[key]=average_gallery(gallery),task_names,len(gallery)
                direction,instructions,ng=cache[key]
                result=margins(direction,pair['event'],pair['control']);r=original_preds[label][seed,task,start]
                assert r['training_instructions']==len(instructions)
                for method,v in result.items():
                    prior=r['scores'][method];err=abs(v['margin']-prior['margin']);max_diff=max(max_diff,err);checks+=1
                    assert v['correct']==prior['correct'] and err<1e-9
                m.setdefault('folds',{})[fold]=dict(sources=instructions,source_pairs=ng,prediction=result)
                original_rows.append((task,result))
                second=tapes[actor,seed,task,32 if start==14 else 14]
                t=m['event'][-1]['tick'];choices=np.flatnonzero(second['calls']==t)
                if not len(choices):sync_reasons['other_tape_already_ended']+=1;continue
                if second['held'][:t+1].any():sync_reasons['other_tape_already_lifted']+=1;continue
                alt=query_features(second,int(choices[0]));sync=margins(direction,pair['event'],alt);original_supported.append((task,result))
                residual=(pair['event']['kinematics']-alt['kinematics']).reshape(2,4)
                xy=float(50*np.linalg.norm(residual[:,:3]));jaw=float(20*np.linalg.norm(residual[:,3]))
                m['folds'][fold]['same_tick']=dict(start=second['start'],scores=sync,hand_mm=xy,jaw_mm=jaw);sync_rows.append((task,sync));physical_residual.append((xy,jaw));sync_reasons['supported']+=1
                if fold==FOLDS[0]:
                    sheet=Image.new('RGB',(384,128))
                    with np.load(second['path']) as f:frames=sprite(second,f['rgb'],second['calls'][choices[0]-2:choices[0]+1],sheet,0)
                    sheet.save(root/'frames'/(m['id']+'_equal_time.webp'),lossless=True);m['same_tick_frames']=frames
            original_stat=macro(original_rows);sync_stat=macro(sync_rows);sync_stat['eligibility']=dict(sync_reasons)
            if physical_residual:
                sync_stat['hand_mm_q10_median_q90']=quant([v[0] for v in physical_residual]);sync_stat['jaw_mm_q10_median_q90']=quant([v[1] for v in physical_residual])
            for method,g in original_stat['rates'].items():
                claimed=official['groups'][label]['rates'][method];assert abs(claimed['task_macro']-g['rate'])<1e-12
                assert np.max(np.abs(np.asarray(claimed['task_interval'])-g['ci']))<1e-10
            groups[label]=dict(registered=original_stat,same_query_tick=sync_stat,registered_on_same_supported_positives=macro(original_supported))
    metadata=[x['meta'] for x in items]
    audit=dict(source_sha256_checks=len(tapes),eligible_tapes=len(items),recomputed_feature_margins=checks,max_abs_margin_difference=max_diff,max_matching_metric_difference=max(differences),distinct_instruction_texts=len(texts),support=stage_stats,groups=groups,
               same_time_design='Unregistered no-refit sensitivity specified after reading the original results. Reuse the same held-out source direction. The other archived start of the same instruction, same actor, same training seed and same query time must still run and must never have held its target at a rise of 25 mm by this query. All supported pairs retained. This comparison changes the layout and may retain a difference in hand/jaw motion; no age cue is available. Original folds and all denominators are preserved.')
    write(root/'audit.json',audit);write(root/'cases.json',metadata)
    return root,audit,metadata
