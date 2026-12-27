"""Pair native errors and quantify task, instruction, and scene clustering."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write(p,obj):
    data=json.dumps(obj,indent=1,allow_nan=False);tmp=p.with_suffix('.tmp');tmp.write_text(data);tmp.replace(p)


def cluster_weights(categories):
    groups,inverse=np.unique(categories,return_inverse=True);sizes=np.bincount(inverse)
    rng=np.random.default_rng(234712)
    sampled=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=20000)
    weights=sampled[:,inverse];return weights,weights/sizes[inverse],groups,inverse


def estimator(x,weights):
    mass=weights.sum(1);ok=mass>0
    means=(weights[ok]@x)/mass[ok,None] if x.ndim==2 else (weights[ok]@x)/mass[ok]
    return np.quantile(means,[.025,.975],axis=0).tolist()


def run(root):
    out=root/'confirm_reach';plan=json.loads((out/'protocol.json').read_text());roster=json.loads((out/'roster.json').read_text())
    assert plan['roster']==sha(out/'roster.json')
    old=json.loads((root/'closed_reach/native_lock.json').read_text());assert old['camera']==plan['camera_runtime']
    cases=plan['cases'];ids=np.array([c['task'] for c in cases]);assert len(np.unique(ids))==78
    past={str(np.load(root/'closed_reach/scenes'/name)['fork']) for name in old['files']}
    origins={};files={};rows=[];proof={};arms=plan['arms']
    for c in cases:
        meta=roster['items'][str(c['task'])];task_name=meta['instruction']
        for g in range(2):
            name=c['key']+f'_g{g}';p=out/'scenes'/(name+'.npz');files[p.name]=sha(p)
            with np.load(p,allow_pickle=False) as f:
                assert f['arms'].tolist()==arms and str(f['instruction'])==task_name
                assert json.loads(str(f['camera']))==plan['camera_runtime']
                assert f['q'].shape==(3,32,8) and f['rgb'].shape==(3,4,224,224,3)
                assert np.array_equal(f['reference_q'],f['q'][-1]) and np.array_equal(f['reference_images'],f['rgb'][-1])
                assert np.array_equal(f['rgb_target'],f['reference_images'][-1])
                initial=str(f['initial']);fork=str(f['fork']);frame=ah(f['rgb_start']);goal_hash=ah(f['rgb_target'])
                assert f['fingerprints'].tolist()==[[initial,fork]]*3 and f['origin_frame_sha'].tolist()==[frame]*3 and goal_hash==str(f['goal_frame_sha'])
                assert f['reference_cmd'].tolist()==c['goals'][g] and np.array_equal(f['choices'][-1],f['reference_cmd'])
                origin=(initial,fork,frame)
                if c['key'] in origins:assert origins[c['key']]==origin
                origins[c['key']]=origin;proof[name]=dict(native_initial=initial,native_fork=fork,initial_rgb=frame,goal_rgb=goal_hash,choices=f['choices'].tolist(),path=p.name)
                q=np.concatenate([np.broadcast_to(f['q_start'],(3,1,8)),f['q']],axis=1).astype('float64')
                delta=(q[:,:,:3]-f['reference_q'][-1,:3].astype('float64'))*1000
                err=np.linalg.norm(delta,axis=2);assert np.isfinite(err).all() and err[-1,-1]==0
                for i,arm in enumerate(arms):
                    rows.append(dict(key=name,task=c['task'],init=c['init'],goal=g,bands=c['bands'][g],language=meta['normalized'],scene=meta['scene'],
                        instruction=task_name,arm=arm,initial=float(err[i,0]),final=float(err[i,-1]),within10=float(err[i,-1]<=10),
                        within3=float(err[i,-1]<=3),mean_error=float(err[i,1:].mean()),by_tick=err[i].tolist(),chosen=f['choices'][i].tolist()))
    assert len(files)==156 and len(rows)==468 and len(origins)==78
    assert Counter(tuple(c['bands'][g]) for c in cases for g in range(2))=={(0,0):39,(0,1):39,(1,0):39,(1,1):39}
    overlaps=[k for k,x in origins.items() if x[1] in past]
    assert len({x[1] for x in origins.values()})==78 and not overlaps
    write(out/'native_lock.json',dict(protocol=sha(out/'protocol.json'),roster=sha(out/'roster.json'),bank=plan['bank'],camera=plan['camera_runtime'],files=files,
         checks=proof,records=len(rows),verified_reference_generations=156,native_trajectories_including_target_generation=624,applied_controls_excluding_shared_histories=19968,
         distinct_native_forks=78,known_previous_physical_fork_matches=overlaps,missing_cases=[],camera_weights_and_all_references_match=True))
    write(out/'trajectories.json',rows)
    with (out/'trajectories.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    categories={'task':ids,'instruction':np.array([roster['items'][str(i)]['normalized'] for i in ids]),'scene':np.array([roster['items'][str(i)]['scene'] for i in ids])}
    weights={tag:cluster_weights(category) for tag,category in categories.items()}
    # Draw independent scene and language multiplicities for the crossed sensitivity.
    sc=weights['scene'][3];ng=sc.max()+1;draws=np.random.default_rng(234713).multinomial(ng,np.ones(ng)/ng,size=20000)
    cross=weights['instruction'][0]*draws[:,sc]
    results={};summary={};tails={};tasks={};bands={}
    for arm in arms:
        a=[r for r in rows if r['arm']==arm];summary[arm]={};tasks[arm]={}
        for m in ('initial','final','within10','within3','mean_error','by_tick'):
            x=np.array([np.mean([r[m] for r in a if r['task']==i],axis=0) for i in ids]);tasks[arm][m]=x
            summary[arm][m]=dict(mean=x.mean(0).tolist(),task_interval=estimator(x,weights['task'][0]),per_task=x.tolist())
        f=[r['final'] for r in a];tails[arm]={f'p{v}':float(np.percentile(f,v)) for v in [25,50,75,90,95,99,100]}
        tails[arm]['worst']=[{k:r[k] for k in ('task','language','scene','key','initial','final')} for r in sorted(a,key=lambda a:-a['final'])[:5]]
        bands[arm]={}
        for b in [(0,0),(1,1),(0,1),(1,0)]:
            arr=[r for r in a if tuple(r['bands'])==b];assert len(arr)==39
            bands[arm][','.join(map(str,b))]=dict(goals=len(arr),mean_mm=float(np.mean([r['final'] for r in arr])),hits10=int(sum(r['within10'] for r in arr)))
    for m in ('final','within10','within3','mean_error','by_tick'):
        x=tasks['inertia'][m]-tasks['dino'][m];results[m]=dict(task_weighted_mean=x.mean(0).tolist(),per_task=x.tolist(),clusters={})
        for label,(w,w_eq,group,ix) in weights.items():
            av=np.array([x[ix==i].mean(0) for i in range(len(group))])
            result=dict(n=len(group),task_weighted_interval=estimator(x,w),equal_cluster_mean=av.mean(0).tolist(),equal_cluster_interval=estimator(x,w_eq))
            if x.ndim==1:
                result['groups']={str(k):dict(tasks=int((ix==j).sum()),delta=float(av[j]),leave_one_out=float(x[ix!=j].mean())) for j,k in enumerate(group)}
            results[m]['clusters'][label]=result
        results[m]['crossed_task_weighted_interval']=estimator(x,cross)
    contexts={}
    metadata=[roster['items'][str(i)] for i in ids]
    masks={'words_new_to_source_and_previous':np.array([not m['source']['same_words'] and not m['previous_test']['same_words'] for m in metadata]),'scene_family_new_to_previous':np.array([not m['previous_test']['same_scene_label'] for m in metadata]),'scene_family_shared_with_previous':np.array([bool(m['previous_test']['same_scene_label']) for m in metadata])}
    masks['words_and_scene_both_new']=masks['words_new_to_source_and_previous'] & masks['scene_family_new_to_previous']
    for group,mask in masks.items():
        group_weights=cluster_weights(ids[mask])[0];entry={}
        for m in ('final','within10'):
            values={a:tasks[a][m][mask] for a in ('dino','inertia')};d=values['inertia']-values['dino'];entry[m]=dict(**{a:float(v.mean()) for a,v in values.items()},delta=float(d.mean()),interval=estimator(d,group_weights))
        contexts[group]=dict(tasks=ids[mask].tolist(),**entry)
    write(out/'results.json',dict(contexts=contexts,lock=sha(out/'native_lock.json'),roster=sha(out/'roster.json'),task_ids=ids.tolist(),summary=summary,paired=results,tails=tails,bands=bands,bootstrap_rows=20000,
        valid_crossed_draws=int((cross.sum(1)>0).sum()),missing_cases=[],tasks=78,instructions=roster['distinct_instructions'],scene_families=roster['distinct_scenes']))
    print('Final mm',{arm:summary[arm]['final']['mean'] for arm in arms},results['final']['clusters']['task']['task_weighted_interval'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)

