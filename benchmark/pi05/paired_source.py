"""Collect both unchanged behavior laws before fitting either, with common reset eligibility."""
import argparse
import json
from pathlib import Path
import time

import jax
import optax
from benchmark_runtime import NativePolicy
from enroll import enroll
from package import publish
from paired_env import start
from pilot_data import digest,write
import return_law as law
from source_fit import LR, RUNGS, load_state, snapshot_state, update, when_collected

ARMS=('native_return','geometry_return')


def read(p):
    return json.loads(p.read_text())


def run(root,rung,port):
    tag=f'step{rung:06d}'
    central=root/'return_evidence/common_masks'/tag
    central.mkdir(parents=True,exist_ok=True)
    seal=central/'released.json'
    if seal.exists():return
    archive=root/'unmatched_source/step000128/preservation.json'
    assert archive.exists()
    source_registration=root/'return_evidence/source_plan.json'
    plan=enroll(root/'registry')
    assert plan==read(source_registration)
    groups=plan[str(rung)]
    policies={};states={};summaries={a:[] for a in ARMS};spent={a:0. for a in ARMS};loads={}
    opt=optax.adam(LR)
    for arm in ARMS:
        path=root/'outputs'/('stock' if arm=='native_return' else 'turn')/tag
        t=time.monotonic()
        head=law.initial();state=opt.init(head)
        if rung!=RUNGS[0]:
            previous=root/'outputs'/arm/f'step{RUNGS[RUNGS.index(rung)-1]:06d}'
            head=law.load(previous/'law.npz')
            assert law.digest(head)==read(previous/'receipt.json')['law_sha256']
            state=load_state(previous/'return_optimizer.npz',opt.init(head))
        policies[arm]=NativePolicy.from_motor(root,arm,path,head);states[arm]=state
        loads[arm]=time.monotonic()-t;spent[arm]+=loads[arm]
    env=start(port)
    try:
        env.fresh_reset('spatial',0,21)
        for i,rows in enumerate(groups):
            ids=[r['id'] for r in rows];assert len(set(ids))==20
            folders={a:root/'return_evidence'/a/tag/f'batch{i}' for a in ARMS}
            before={a:law.digest(policies[a].head) for a in ARMS}
            if all((folders[a]/'update.json').is_file() for a in ARMS):
                for a in ARMS:
                    f=folders[a];s=read(f/'update.json')
                    assert s['before']==before[a] and s['behavior_motor']==policies[a].base_sha
                    policies[a].head=law.load(f/'after.npz');assert law.digest(policies[a].head)==s['after']
                    states[a]=load_state(f/'optimizer.npz',states[a]);summaries[a].append(s)
                    spent[a]+=s['source_collection_wall_seconds']+s['update_wall_seconds']
                continue
            inherited=read(archive)['missing_before_any_action'] if rung==128 and i==1 else []
            withheld={a:[] for a in ARMS}
            collected={a:0. for a in ARMS}
            for a in ARMS:
                f=folders[a];f.mkdir(parents=True,exist_ok=True)
                t=time.monotonic()
                for r in rows:
                    if r['id'] in inherited:continue
                    result=when_collected(env,policies[a],r,f,before[a])
                    if result['goal'] is None:withheld[a].append(r['id'])
                    print('Paired source',rung,i,a,r['id'],'observed' if result['goal'] is not None else 'withheld',flush=True)
                collected[a]=time.monotonic()-t
            excluded=set(inherited).union(*withheld.values())
            eligible=[row for row in rows if row['id'] not in excluded]
            exact=[]
            for r in eligible:
                c=r['id'];left,right=(read(folders[a]/(c+'.json')) for a in ARMS)
                assert left['initial']==right['initial'] and left['case']==right['case']==r
                exact.append(left['initial'][0])
            mask=dict(step=rung,group=i,registered_ids=ids,denominator=20,retained_ids=[r['id'] for r in eligible],
                      excluded_ids=[c for c in ids if c in excluded],withheld_by_arm=withheld,
                      inherited_ineligible=inherited,behavior=before,matched_reset_sha256=exact,
                      fresh_rollouts=True,source_plan_sha256=digest(source_registration))
            mf=central/f'batch{i}.json'
            if mf.exists():assert read(mf)==mask
            else:write(mf,mask)
            if any(withheld.values()):
                approval=central/f'batch{i}.approved.json'
                if not approval.exists() or read(approval).get('mask_sha256')!=digest(mf):
                    raise RuntimeError(f'New pre-action exclusions require a shared eligibility release: {mf}')
            for a in ARMS:
                f=folders[a];report=f/'update.json'
                if report.exists():
                    s=read(report);assert s['before']==before[a] and s['common_mask_sha256']==digest(mf)
                    policies[a].head=law.load(f/'after.npz');states[a]=load_state(f/'optimizer.npz',states[a])
                else:
                    t=time.monotonic()
                    h,st,s=update(policies[a],opt,states[a],eligible,f)
                    s.update(registered_cases=ids,registered_denominator=20,common_mask_sha256=digest(mf),
                             observed_training_episodes=len(eligible),source_collection_wall_seconds=collected[a],
                             update_wall_seconds=time.monotonic()-t,optimizer='Adam',learning_rate=LR,
                             baseline_value=0.,behavior_version=f'{a}-{rung}-{i}-source-paired',
                             batch_loss=sum(s['whole_episode_losses'])/20)
                    policies[a].head=h;states[a]=st
                    law.save(f/'after.npz',h);snapshot_state(f/'optimizer.npz',st);write(report,s)
                spent[a]+=s['source_collection_wall_seconds']+s['update_wall_seconds'];summaries[a].append(s)
    finally:
        env.close()
    source_counts={}
    for a in ARMS:
        out=root/'outputs'/a/tag;out.mkdir(parents=True,exist_ok=True)
        evidence=root/'return_evidence'/a/tag;record=evidence/'verified.json'
        hs=law.save(out/'law.npz',policies[a].head);snapshot_state(out/'return_optimizer.npz',states[a])
        source_counts[a]=sum(s['episodes'] for s in summaries[a])
        receipt=dict(arm=a,step=rung,model=policies[a].base_sha,final_law=hs,motor_load_seconds=loads[a],
                     exclusive_device_wall_seconds=spent[a],time_scope='Model load plus isolated native collection and return gradients for this arm; pre-reconciliation launches are archived separately.',
                     source_registration=digest(source_registration),updates=summaries[a],
                     registered_source_episodes=40,eligible_source_episodes=source_counts[a])
        write(record,receipt);publish(root,a,rung,hs,digest(record))
    assert len(set(source_counts.values()))==1
    release=dict(registered=40,eligible=source_counts,source_registration=digest(source_registration),
                 both_models={a:digest(root/'outputs'/a/tag/'receipt.json') for a in ARMS},
                 masks={f.name:digest(f) for f in sorted(central.glob('batch?.json'))})
    write(seal,release)
    if rung==128:write(root/'return_evidence/common_mask128/released.json',release)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rung',type=int,choices=RUNGS);p.add_argument('--port',type=int,default=33220)
    p.add_argument('--root',type=Path,default=Path('/workspace/libero_backend_v1'))
    run(**vars(p.parse_args()))
