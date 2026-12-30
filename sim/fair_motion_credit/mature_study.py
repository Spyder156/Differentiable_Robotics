"""Collect, fit, deploy and verify the prospective mature common-motor supplement."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import time
import numpy as np

from dispatch import ROOT,REMOTE,SSH,command,pack
from fit_dispatch import raw_npz,receive
from mature_protocol import MATURE,register,TAGS
from onpolicy_host import collect,verify
from prefix_audit import before
from protocol import digest,record
from resume import native_loop
from whole_dispatch import transfer
from whole_grade import trace,comparison,profile


def remaining():
    end=datetime(2026,12,30,17,30,tzinfo=timezone.utc)
    return int((end-datetime.now(timezone.utc)).total_seconds())


def parent_assets():
    protocol=json.loads((MATURE/'registration.json').read_text())
    return protocol['parent'],{t:ROOT.parent/'models'/f'{t}_11_9600.pt' for t in ('direct','turn','fixed')}


def stage_parent():
    manifest,paths=parent_assets()
    for mode,path in paths.items():
        assert digest(path)==manifest[mode]
    sha=manifest['fixed'];path=paths['fixed'];dst=REMOTE+'/motor_'+sha[:16]+'.pt'
    # Keep the original pod's nearly full overlay intact. Only this study's compact parent goes in RAM.
    target='/dev/shm/aktok_fair_motion_mature_'+sha[:16]+'.pt'
    script=f'''set -eu
mkdir -p {REMOTE}
if test -e {dst}; then test "$(sha256sum {dst} | cut -d' ' -f1)" = {sha}; exit; fi
test "$(df -PB1 /dev/shm | tail -1 | awk '{{print $4}}')" -gt {path.stat().st_size+1048576}
cat > {target}.part
test "$(sha256sum {target}.part | cut -d' ' -f1)" = {sha}
mv {target}.part {target}
ln -s {target} {dst}
'''
    with path.open('rb') as stream:
        command(script,stdin=stream)
    return dst


def snapshot():
    out=MATURE/'producer';out.mkdir(exist_ok=True)
    here=Path(__file__).parent
    files={n:(ROOT/'source/producer'/n).read_bytes() for n in ('pixel_model.py','prior_actor.py','collect.py')}
    for n in ('onpolicy_collect.py','mature_collect.py','mature_train.py','onpolicy_train.py','whole.py','runtime.py'):
        files[n]=(here/n).read_bytes()
    for n in ('calibrate.py','learning.py','fit_remote.py'):
        files[n]=(ROOT/'models/source'/n).read_bytes()
    for n,data in files.items():
        p=out/n
        if p.exists():assert p.read_bytes()==data
        else:p.write_bytes(data)
    record(out/'code_lock.json',dict(source={n:hashlib.sha256(b).hexdigest() for n,b in files.items()},
           study=digest(MATURE/'registration.json')),True)


def source_stage(args):
    out=MATURE/'source';frozen=MATURE/'producer'
    h,paths=parent_assets()
    def batch(opt):
        if remaining()<=4:
            return False
        return collect(opt.width,opt.port,out=out,parent=h['fixed'],donor_paths={m:paths[m]for m in ('direct','turn')},
                       extra={n:(frozen/n).read_bytes() for n in ('onpolicy_collect.py','mature_collect.py')},
                       entry='mature_collect.py',remote_name='mature_source',limit_seconds=remaining())
    native_loop(batch,args,out)
    if len(list((out/'branches').glob('*.npz')))!=360:
        return False
    if not(out/'release/verified.json').exists():
        verify(out)
    return True


def fit_stage():
    root=MATURE;out=root/'fits';out.mkdir(exist_ok=True)
    if (out/'weights_lock.json').exists():
        return
    parent,paths=parent_assets();cfg=root/'source/release';release=json.loads((cfg/'verified.json').read_text())
    for n,sha in release['files'].items():assert digest(cfg/n)==sha
    inputs={n:(cfg/n).read_bytes() for n in ('sensor.npz','rewards.npz')}
    for k in ('direct','turn'):inputs[k+'.pt']=paths[k].read_bytes()
    cases=json.loads((root/'source/source_cases.json').read_text())
    rates=[]
    for c in cases:
        if not c['capture_rate']:continue
        p=root/'source/branches'/(c['id']+'_now.npz')
        with np.load(p)as z:
            assert len(z['a'])==len(z['tape_front'])==len(z['tape_wrist']) and c['split']=='validation' and c['layout']==7
            inputs['rates/'+c['id']+'.npz']=raw_npz(id=np.asarray(c['id']),front=z['tape_front'],wrist=z['tape_wrist'],
                q=z['q'][:-1],prev=z['prev'],language=z['tape_language'])
            rates.append(dict(id=c['id'],steps=len(z['a']),source_paid=len(z['launch']),donor=c['donor'],sha256=digest(p)))
    assert len(rates)==30 and Counter(r['donor']for r in rates)=={'direct':15,'turn':15}
    record(out/'rate_tapes.json',rates,True)
    lock=out/'input_lock.json'
    record(lock,dict(source=digest(cfg/'verified.json'),cost_tapes=digest(out/'rate_tapes.json'),
            protocol=digest(root/'registration.json'),code=digest(root/'producer/code_lock.json'),
            inputs={k:hashlib.sha256(v).hexdigest()for k,v in inputs.items()},parents=parent),True)
    names=['warm_direct','warm_turn']+[f'{c}_{m}_{s}'for s in (11,22,33)for m in ('direct','turn')for c in ('true','masked')]
    done=[]
    for name in names:
        receipt=out/(name+'.json')
        if receipt.exists():
            d=json.loads(receipt.read_text());assert d['sha256']==digest(out/(name+'.pt'))
            if 'selected_state_sha' in d:assert d['selected_state_sha']==digest(out/(name+'.selected.pt'))
            done.append(name)
    inputs['config.json']=json.dumps(dict(resume=done,inputs=digest(lock))).encode()
    remote=REMOTE+'/mature_fit'
    files={n:(root/'producer'/n).read_bytes()for n in ('mature_train.py','onpolicy_train.py','fit_remote.py','calibrate.py','learning.py','pixel_model.py','prior_actor.py','runtime.py')}
    entry=Path(__file__).with_name('mature_fit_entry.py')
    files[entry.name]=entry.read_bytes()
    shim=out/'runtime_compatibility.json'
    record(shim,dict(original_code=digest(root/'producer/code_lock.json'),shim=hashlib.sha256(files[entry.name]).hexdigest(),
                source_helper_sha=digest(root/'producer/learning.py'),original_error='ImportError: display_projection is named source_display_projection in the preregistered source helper.',
                change='Bind one alternate name to the exact same existing source-only PCA function before importing the frozen fit. The sealed acquisition, optimizer, model, threshold selection and target roster remain byte-identical.',
                support_at_repair=dict(source_paths=360,trained_models=0,target_paths=0)),True)
    command(f'mkdir -p {remote} && tar -xf - -C {remote}',input=pack(files))
    with(out/'fit.log').open('ab',buffering=0)as log,subprocess.Popen(SSH+[f'cd {remote} && PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u mature_fit_entry.py {REMOTE}/motor_{parent["fixed"][:16]}.pt'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as proc:
        payload=pack(inputs);proc.stdin.write(struct.pack('>Q',len(payload)));proc.stdin.write(payload);proc.stdin.flush()
        receive(proc,out,{n+x for n in names for x in ('.json','.pt','.selected.pt')})
    docs={n:json.loads((out/(n+'.json')).read_text()) for n in names}
    for seed in (11,22,33):
        fits=[v for k,v in docs.items()if not k.startswith('warm_') and v['seed']==seed]
        assert len(fits)==4 and len({v['source_order']for v in fits})==1
    for n,v in docs.items():
        assert v['sha256']==digest(out/(n+'.pt'))
        if 'selected_state_sha' in v:
            assert v['selected_state_sha']==digest(out/(n+'.selected.pt'))
        if n.startswith('masked'):
            assert not any(v['raw_reward_gradient']['param_l2'].values())
    record(out/'weights_lock.json',dict(source=digest(lock),parent=parent['fixed'],weights={n:d['sha256']for n,d in docs.items()},
            receipts={n:digest(out/(n+'.json'))for n in names},runtime_compatibility=digest(shim),nominal_updates=60),True)


def test_setup():
    root=MATURE;out=root/'native';out.mkdir(exist_ok=True)
    modeldir=out/'weights';modeldir.mkdir(exist_ok=True)
    fitted=json.loads((root/'fits/weights_lock.json').read_text());weights={};thresholds={}
    for tag in TAGS[1:]:
        name=tag if tag.startswith('warm')else tag+'_11'
        src=root/'fits'/(name+'.pt');sha=digest(src);assert fitted['weights'][name]==sha
        alias=modeldir/(tag+'.pt')
        if not alias.exists():os.link(src,alias)
        assert digest(alias)==sha
        meta=json.loads((root/'fits'/(name+'.json')).read_text())
        weights[tag]=sha
        thresholds[tag]=dict(threshold=meta['threshold']if tag.startswith('warm')else meta['rate']['threshold'],
                 updates=meta['used_updates'],source_validation_selected=meta.get('validation_selected'),
                 source_tape_rate=meta.get('rate',{}).get('calls'),original_source=digest(root/'fits'/(name+'.json')))
    lock=out/'deployment_lock.json'
    record(lock,dict(roster=digest(root/'target_roster.json'),registration=digest(root/'registration.json'),parent=fitted['parent'],
         weights=weights,thresholds=thresholds,source_fit=digest(root/'fits/weights_lock.json'),source_code=digest(root/'producer/code_lock.json')),True)
    return out,modeldir,lock,weights,fitted['parent']


def target_batch(args):
    out,modeldir,lock,weights,parent=test_setup()
    if remaining()<=4:return False
    roster=json.loads((MATURE/'target_roster.json').read_text())
    todo=[r for r in roster if not(out/r['tag']/(r['case']['id']+'.npz')).exists()][:56]
    if not todo:return False
    remote=REMOTE+'/mature_test'
    code={n:(MATURE/'producer'/n).read_bytes()for n in ('whole.py','runtime.py','pixel_model.py','prior_actor.py','collect.py')}
    command(f'mkdir -p {remote} && tar -xf - -C {remote}',input=pack(code))
    transfer(out,modeldir,remote,lock,weights,parent,todo,args.width,args.port,limit_seconds=remaining())
    return True


def grade():
    root=MATURE;out=root/'native'
    if not (out/'deployment_lock.json').exists():
        return
    roster=json.loads((root/'target_roster.json').read_text());lock=digest(out/'deployment_lock.json')
    stream={q['name']:q for q in (json.loads(x)for x in (out/'transport.jsonl').read_text().splitlines())}
    cases={};groups={t:{} for t in TAGS}
    for row in roster:
        tag=row['tag'];c=row['case'];k=tag+'/'+c['id']+'.npz';p=out/k;cases[c['id']]=row['wave']
        if not p.exists():continue
        y=trace(p,row,lock);assert y['pub']==stream[k]['sha'] and p.stat().st_size==stream[k]['size']
        groups[tag][c['id']]=y
    level=0
    for wave in range(1,6):
        ids={k for k,w in cases.items()if w<=wave}
        if not all(ids<=set(g)for g in groups.values()):break
        level=wave
    ids=[k for k,w in cases.items() if w<=level];contrasts={}
    for primary,baseline in [('true_direct','masked_direct'),('true_turn','masked_turn'),('true_turn','true_direct'),
       ('true_direct','warm_direct'),('true_turn','warm_turn'),('masked_direct','warm_direct'),('masked_turn','warm_turn')]+[(n,'fixed10')for n in TAGS[1:]]:
        if not ids:continue
        names=[('all',ids),('familiar',[k for k in ids if not k.startswith('10_')]),('long',[k for k in ids if k.startswith('10_')])]
        score={g:comparison(groups[primary],groups[baseline],q)for g,q in names}
        prefixes=[]
        for k in ids:
            with np.load(out/primary/(k+'.npz'))as x,np.load(out/baseline/(k+'.npz'))as y:
                prefixes.append(before(x,y))
        score['prefix']=dict(n=len(ids),strict=sum(v['exact']for v in prefixes),commands_and_plans=sum(v['control_exact']for v in prefixes),
                             distinct_schedules=sum(v['boundary_diverged']for v in prefixes))
        contrasts[primary+'_vs_'+baseline]=score
    record(root/'summary.json',dict(registered=280,completed_paths=sum(len(v)for v in groups.values()),balanced_wave=level,matched_starts=len(ids),
          arms={t:profile([g[i] for i in ids])for t,g in groups.items()} if ids else {},contrasts=contrasts,
          rollout_receipt=digest(out/'transport.jsonl'),source_hash=digest(root/'source/release/verified.json'),weight_hash=digest(root/'fits/weights_lock.json')))
    weights=json.loads((root/'fits/weights_lock.json').read_text())
    public={}
    for name,sha in weights['weights'].items():
        receipt=root/'fits'/(name+'.json')
        assert digest(receipt)==weights['receipts'][name]
        v=json.loads(receipt.read_text())
        assert digest(root/'fits'/(name+'.pt'))==sha==v['sha256']
        if 'selected_state_sha' in v:
            assert v['selected_state_sha']==digest(root/'fits'/(name+'.selected.pt'))
        public[name]=dict(used=v['used_updates'],selected=v.get('validation_selected'),
                          maximum_parameter_change=v.get('maximum_initial_parameter_change'),
                          source_order=v.get('source_order'),threshold=v.get('rate',{}).get('threshold',v.get('threshold')),
                          initial_state=v['warm_state'],pre_calibration_state=v.get('before_rate_state'),
                          mixed_rank=v.get('mixed_rank'),gradient=v.get('raw_reward_gradient'))
    counts={name:len(table)for name,table in groups.items()}
    assert sum(counts.values())==len(stream) and len(contrasts) in (0,13)
    complete=(len(ids)==40 and all(n==40 for n in counts.values()))
    same_start=sum(len({tuple(g[k]['start'])for g in groups.values()})==1 for k in ids)
    src=json.loads((root/'source/release/verified.json').read_text())
    receipts={p:digest(root/p)for p in ('registration.json','source/transport.jsonl','source/release/verified.json',
          'source_comparison.json','fits/input_lock.json','fits/weights_lock.json','native/deployment_lock.json',
          'native/transport.jsonl','summary.json')}
    record(root/'verified.json',dict(complete=complete,registered_source_trajectories=360,
          source_trajectories=2*src['enrolled'],source_strict_forks=src['strict'],source_balanced_forks=src['balanced'],
          source_applied_controls=src['applied'],source_paid_plans=src['calls'],source_groups=src['support'],
          registered_target_trajectories=280,actual_target_by_condition=counts,balanced_starts=len(ids),
          identical_resets_all_seven=same_start,all_actual_target_controls=sum(v['steps']for g in groups.values()for v in g.values()),
          all_paid_target_plans=sum(v['calls']for g in groups.values()for v in g.values()),model_choices=public,
          source_fits=12,source_initializations=2,action_motors=1,receipts=receipts))
    print(root/'summary.json',len(ids),'balanced starts',flush=True)


def run(args):
    register();snapshot()
    if args.mode=='register':return
    if args.mode=='grade':grade();return
    for path in ('native/verified.json','onpolicy/confirmation/summary.json','fullstep/duration/summary.json'):
        while not(ROOT/path).exists():
            if remaining()<3600:return
            time.sleep(10)
    if remaining()<=4:return
    stage_parent()
    if not source_stage(args):return
    from mature_source_summary import run as source_report
    source_report()
    fit_stage()
    native_loop(target_batch,args,MATURE/'native')
    grade()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('register','run','grade'),default='run')
    p.add_argument('--width',type=int,default=3);p.add_argument('--port',type=int,default=27840)
    run(p.parse_args())
