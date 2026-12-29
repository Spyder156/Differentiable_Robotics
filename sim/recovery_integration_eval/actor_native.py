"""Independent end-to-end live motor verification, matching seeds and physical starts."""
from pathlib import Path
import argparse
import json
import numpy as np
from common import read,save,digest,paired
from native_branches import sheet

SEEDS=(11,22,33)


def native_path(root,name,id):
    return root/'native/test/live'/name/(id+'.npz')


def inspect(p,case,tag,policy,expected,media=None):
    with np.load(p) as z:
        assert str(z['id'])==case['id'] and str(z['model'])==tag and str(z['policy'])==policy
        assert str(z['actor_sha256'])==expected
        n=int(z['steps']);cuts=z['launch'].astype(int);plans=z['proposal'];action=z['a']
        ix=np.searchsorted(cuts,np.arange(n),side='right')-1
        assert action.shape==(n,7) and n==len(z['ticks']) and np.array_equal(action,plans[ix,np.arange(n)-cuts[ix]])
        assert np.array_equal(z['prev'][1:],action[:-1])
        fire=int(z['fork']);planned=list(range(0,n,10))
        if fire>=0:planned.append(fire);assert fire%10==5
        assert sorted(planned)==cuts.tolist()
        opportunities=json.loads(str(z['opportunities']))
        assert len(opportunities)==len({o['stage'] for o in opportunities}) and len(opportunities)<=2
        assert {int(o['tick']) for o in opportunities if o['request']}==({fire} if fire>=0 else set())
        for o in opportunities:
            if policy in ('signed','direct'):
                assert len(o['per_seed'])==3 and abs(np.mean(o['per_seed'])-o['score'])<3e-6 and (o['score']>0)==o['request']
            else:assert (policy=='always_'+o['stage'])==o['request']
        j=int(z['truth_target']);g=z['truth_grasp'][:,j];height=z['truth_rise'][:,j];ct=z['truth_touch'][:,j].any(axis=1)
        stages=np.where(g & (height>=.025),3,np.where(g,2,ct.astype(int))).astype(int)
        result=dict(id=case['id'],task=case['task_name'],mode=case['mode'],init=case['init'],heldout=case['meta']['heldout'],instruction=str(z['instruction']),
             actor=tag,policy=policy,initial=str(z['initial']),exterior=str(z['front_hash'][0]),wrist=str(z['wrist_hash'][0]),physics=str(z['physics'][0]),
             measured_q=str(z['q_hash'][0]),goal=bool(z['success']),steps=n,calls=len(cuts),fork=fire,early=int(z['early']),late=int(z['late']),
             max_stage=int(stages.max()),held_ticks=int(np.sum(stages==3)),opportunities=opportunities,source=digest(p),actor_sha=expected,gate_sha=str(z['gate_sha256']))
        if media:
            m=dict(w=z['rgb'].shape[2],h=z['rgb'].shape[1],ticks=z['frames'].tolist(),stage=stages.tolist())
            for view in ('rgb','wrist'):
                name=tag+'_'+policy+'_'+case['id']+'_'+view+'.webp'
                sheet(media/name,z[view]);m[view]='learned-motor/'+name
            result['film']=m
    return result


def panel(a,b):
    keys=sorted(set(a)&set(b))
    if not keys:return None
    for k in keys:
        assert a[k]['initial']==b[k]['initial'] and a[k]['physics']==b[k]['physics'] and a[k]['measured_q']==b[k]['measured_q']
    tasks=[a[k]['task'] for k in keys]
    exact=[k for k in keys if a[k]['exterior']==b[k]['exterior'] and a[k]['wrist']==b[k]['wrist']]
    result=paired([a[k]['goal'] for k in keys],[b[k]['goal'] for k in keys],tasks)
    result.update(exact_both_cameras=len(exact),calls_a=sum(a[k]['calls'] for k in keys),calls_b=sum(b[k]['calls'] for k in keys),
                  steps_a=sum(a[k]['steps'] for k in keys),steps_b=sum(b[k]['steps'] for k in keys),elective_a=sum(a[k]['fork']>=0 for k in keys),elective_b=sum(b[k]['fork']>=0 for k in keys),
                  lift_a=sum(a[k]['max_stage']==3 for k in keys),lift_b=sum(b[k]['max_stage']==3 for k in keys))
    result['exact_camera_sensitivity']=paired([a[k]['goal'] for k in exact],[b[k]['goal'] for k in exact],[a[k]['task'] for k in exact])
    return result


def stages(root,expected):
    folder=root/'native/test/live'
    return {p.name:len(set(v.stem for v in p.glob('*.npz')) & expected) for p in sorted(folder.glob('*')) if p.is_dir()}


def run(root,approved,film):
    assert approved and digest(root/'model/gates/decision_lock.json')==approved
    assert digest(root/'native/protocol.json')==read(root/'native/controls_protocol.json')['protocol']
    reg=read(root/'native/protocol.json')
    cases={r['id']:r for r in reg['rows'] if r['split']=='test'}
    expected=set(read(root/'native/controls_protocol.json')['planned_native'])
    assert set(cases)==expected and len(expected)==90
    for seed in SEEDS:
        files=[root/'model/models'/f'{family}_{seed}.json' for family in ('ordinary','corrected')]
        if all(f.is_file() for f in files):
            left,right=map(read,files)
            for k in ('seed','steps','anchor','source_manifest','source_trajectories','source_cases','source_frames','ordinary_training_episodes','common_schedule','trainable_parameters'):
                assert left[k]==right[k],(seed,k)
    teaching=read(root/'model/source_manifest.json')
    tasks_by_id={r['id']:r['task_name'] for r in teaching['source']}
    taught={tasks_by_id[r['id']] for r in teaching['selected']}
    records={};coverage=stages(root,expected);seed_results={};schedule_results={}
    med=root/'reader/learned-motor' if film else None
    if med:med.mkdir(exist_ok=True)
    cal=root/'analysis/live_analysis_cache.json';cache=read(cal) if cal.exists() else {}
    for name,n in coverage.items():
        if n!=90:continue
        parts=name.split('_',2)
        if len(parts)!=3:continue
        spec,seed,policy=parts;tag=spec+'_'+seed
        if spec not in ('ordinary','corrected'):continue
        receipts_path=root/'model/models'/(tag+'.json')
        weights=root/'model/models'/(tag+'.pt')
        if not receipts_path.exists() or not weights.exists():continue
        assert weights.stat().st_size>0
        sha=digest(weights);assert sha in json.dumps(read(receipts_path)),tag
        ledger={}
        for id in sorted(expected):
            path=native_path(root,name,id);k=str(path.relative_to(root))
            sig=[path.stat().st_size,path.stat().st_mtime_ns,sha]
            if k in cache and cache[k][0]==sig and (not film or 'film' in cache[k][1]):
                record=cache[k][1]
            else:
                record=inspect(path,cases[id],tag,policy,sha,med);cache[k]=[sig,record]
            ledger[id]=record
        records[name]=ledger
    save(cal,cache)
    for seed in SEEDS:
        a=records.get(f'corrected_{seed}_fixed');b=records.get(f'ordinary_{seed}_fixed')
        if not (a and b):continue
        scopes={'all':set(a),'represented':{k for k in a if not a[k]['heldout']},'withheld':{k for k in a if a[k]['heldout']}}
        scopes.update(taught={k for k in a if a[k]['task'] in taught},
                      enrolled_without_positive={k for k in a if not a[k]['heldout'] and a[k]['task'] not in taught})
        for f in ('task','mode'):
            scopes.update({v:{k for k in a if a[k][f]==v} for v in sorted({r[f] for r in a.values()})})
        seed_results[str(seed)]={name:panel({k:a[k] for k in keys},{k:b[k] for k in keys}) for name,keys in scopes.items()}
    if 'corrected_11_fixed' in records:
        b=records['corrected_11_fixed']
        for name,a in records.items():
            if name.startswith('corrected_11_'):schedule_results[name]=panel(a,b)
    originals={r['id']:r for r in read(root/'analysis/native_test_cases.json')}
    base_controls={}
    for name,ledger in records.items():
        if not name.endswith('_fixed'):continue
        ids=sorted(ledger)
        assert all(originals[k]['start']==ledger[k]['initial'] for k in ids)
        base_controls[name]=paired([ledger[k]['goal'] for k in ids],
             [originals[k]['arms']['carry']['success'] for k in ids],[ledger[k]['task'] for k in ids])
    same_weight=None
    if 'corrected_11_signed' in records and 'corrected_11_direct' in records:
        same_weight=panel(records['corrected_11_signed'],records['corrected_11_direct'])
    pooled={}
    if seed_results:
        scopes={'all':lambda r:True,'withheld':lambda r:r['heldout'],
                'represented':lambda r:not r['heldout'],
                'taught':lambda r:r['task'] in taught,
                'enrolled_without_positive':lambda r:not r['heldout'] and r['task'] not in taught}
        for scope,include in scopes.items():
            v=[]
            for seed in seed_results:
                a=records['corrected_'+seed+'_fixed'];b=records['ordinary_'+seed+'_fixed']
                for key in a:
                    if include(a[key]):v.append((a[key],b[key]))
            pooled[scope]=paired([a['goal'] for a,_ in v],[b['goal'] for _,b in v],[a['task'] for a,_ in v])
            pooled[scope].update(unique_physical_starts=len(set(a['id'] for a,b in v)),
                                 adaptation_seeds=[int(s) for s in seed_results],
                                 lifts=[sum(r[i]['max_stage']==3 for r in v) for i in (0,1)])
    exposure={k:dict(sequences=sum(tasks_by_id[r['id']]==k for r in teaching['selected']),
                     postfork_controls=sum(r['corrective_controls'] for r in teaching['selected'] if tasks_by_id[r['id']]==k)) for k in sorted(set(tasks_by_id.values()))}
    result=dict(registered=90,coverage=coverage,completed_arms=list(records),gate_lock=approved,teaching=exposure,
                motor_vs_ordinary=seed_results,paired_across_seeds=pooled,unmodified_act=base_controls,
                corrected_seed11_fixed_weight_schedules=schedule_results,corrected_seed11_signed_vs_direct=same_weight)
    save(root/'analysis/live_native.json',result)
    save(root/'analysis/live_cases.json',records)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--gate-sha',required=True);p.add_argument('--film',action='store_true');a=p.parse_args();print(run(a.root,a.gate_sha,a.film)['coverage'])
