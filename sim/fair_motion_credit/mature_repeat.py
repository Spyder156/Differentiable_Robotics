"""Freeze five unchanged policies across two untouched layouts, then exchange their signed schedules."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import re
from pathlib import Path
import numpy as np

from dispatch import REMOTE,command,pack
from mature_protocol import MATURE
from mature_study import remaining
from protocol import ROOT,SUITES,WAVES,digest,record
from resume import native_loop
from whole_dispatch import transfer

OUT=ROOT/'mature_replication'
CORE=('fixed10','true_turn','masked_turn','true_direct','masked_direct')
SWAP='reciprocal_turn'


def read(path):
    return json.loads(path.read_text())


def register():
    OUT.mkdir(exist_ok=True)
    choice=OUT/'layouts.json'
    if not choice.exists():
        counts=Counter()
        for path in ROOT.parent.rglob('*.npz'):
            m=re.search(r'_i(\d\d)(?:_|\.|$)',path.name)
            if m:counts[int(m[1])]+=1
        exclude=set(counts)|{0,2,7,8,9,12,13,15,17,18,33,34,36,39,41,42,47}
        prefix='Mature timing independent layout replication/2026-12-30/'
        pool=sorted(set(range(50))-exclude,key=lambda n:hashlib.sha256((prefix+str(n)).encode()).hexdigest())
        assert len(pool)>=2
        record(choice,dict(layouts=pool[:2],excluded=sorted(exclude),all_preexisting_npz_layout_counts=dict(counts),
            selection='First two official LIBERO layout IDs ranked by ascending SHA-256 of '+repr(prefix)+' plus decimal ID; exclude pre-existing fair_motion rollout IDs, named reservations, both original training layouts, validation and initial study33. This selection uses file names only, no target observations or outcomes.'),True)
    layouts=read(choice)['layouts'];spec=MATURE/'native/deployment_lock.json';weights=read(spec)
    roster=[]
    for wave,tasks in enumerate(WAVES,1):
        for task in tasks:
            for suite in SUITES:
                for layout in layouts:
                    case=dict(id=f'{suite}_t{task:02d}_i{layout:02d}_nominal',suite=suite,task=task,init=layout,dy=0.,
                              exposure='heldout_long' if suite=='10' else 'familiar',disturbance='nominal')
                    for tag in CORE:
                        roster.append(dict(wave=wave,tag=tag,model=tag,case=case,donor=None))
    assert len(roster)==400 and len({r['case']['id'] for r in roster})==80
    record(OUT/'roster.json',roster,True)
    record(OUT/'registration.json',dict(layouts=layouts,layout_selection=digest(choice),roster=digest(OUT/'roster.json'),
       source_ancestor=digest(MATURE/'registration.json'),prior_single_layout_result=digest(MATURE/'verified.json'),
       fixed_parent=weights['parent'],unchanged_seven_checkpoint_set=weights['weights'],unchanged_seven_threshold_receipt=digest(spec),
       estimator='All five primary conditions use the identical mature fixed_11_9600 motor and exactly the checkpoint and threshold bytes sealed before the previous layout33 observations. One initial query; eligible renewals after 3..20 controls. Five x40 instructions x2 layouts=400 genuine whole-task trajectories. No training, calibration, case selection or correction uses either new layout. Live sensors for motor and free-renewal policies. Aggregate results independently of layout33.',
       control='After all 400 primary streams finish, extract only launch indices from the true signed clock on the other registered layout of exactly the same instruction. From control zero replay its successive complete positive interlaunch gaps, then repeat cyclically as needed, with original signed observer and common live motor. If donor had no complete gaps use 10. Both reciprocal directions, 80 new native trajectories. This offline donor uses a recorded test trajectory, including its observed duration, as a placement control; it is never a candidate deployable gate. Numerical native order, zero-age start, locks and true paid calls retained.',
       outcome='Separately for each layout and pooled, report terminal goals, paired gains, losses, source-matched costs, actual paid plans, calls per hundred controls, real named held lifts. Contrasts: true signed vs fixed, true signed vs true direct, both true vs masked, masked signed vs fixed, true direct vs fixed, true signed vs swapped. Familiar and withheld long instructions separately. Cluster-bootstrap by instruction including both launches; exact two-sided paired sign flips by task on the aggregate goal difference of both layouts, using all 40 tasks, and sign test on discordant tasks within each single layout. No pooling the initial layout33 data for the new efficacy endpoint. No multiplicity correction. Retain every issued plan, command and initial/prefix camera comparison. Hard original-A cutoff 17:30 UTC; report last completely matched all-arm enrollment wave if coverage is short.',
       utc='2026-12-30',machine='original A, three existing ports 27840..42'),True)
    return roster,weights


def swap_roster(roster):
    layouts=read(OUT/'layouts.json')['layouts']
    jobs=[];proof={}
    for r in roster:
        if r['tag']!='true_turn':continue
        case=r['case'];other=next(n for n in layouts if n!=case['init'])
        donor=case['id'].replace(f"_i{case['init']:02d}_",f'_i{other:02d}_')
        src=OUT/'native/true_turn'/(donor+'.npz')
        with np.load(src) as z:
            ticks=z['launch'];assert len(ticks)>0 and ticks[0]==0
            intervals=np.diff(ticks).astype(int).tolist()
        pattern=intervals or [10]
        assert all(3<=n<=20 for n in pattern)
        proof[case['id']]=dict(donor=donor,source_sha256=digest(src),complete_intervals=len(intervals))
        jobs.append(dict(wave=r['wave'],tag=SWAP,model='true_turn',case=case,donor=pattern))
    assert len(jobs)==80
    record(OUT/'swap_mapping.json',proof,True)
    record(OUT/'swap_roster.json',jobs,True)
    return jobs


def run(args):
    roster,original=register()
    if args.mode=='register':return
    if args.mode=='grade':
        from mature_repeat_grade import grade
        grade();return
    for stage in ('native','swap'):
        if remaining()<5:break
        jobs=roster if stage=='native' else swap_roster(roster)
        where=OUT/stage;where.mkdir(exist_ok=True)
        weights={n:original['weights'][n] for n in CORE if n!='fixed10' and (stage=='native' or n=='true_turn')}
        parent=original['parent'];files=('whole.py','runtime.py','pixel_model.py','prior_actor.py','collect.py')
        code={n:(MATURE/'producer'/n).read_bytes()for n in files}
        lock=where/'deployment_lock.json'
        record(lock,dict(registration=digest(OUT/'registration.json'),source_thresholds=digest(MATURE/'native/deployment_lock.json'),
               roster=digest(OUT/('roster.json'if stage=='native'else'swap_roster.json')),parent=parent,weights=weights,
               source={n:hashlib.sha256(v).hexdigest()for n,v in code.items()}),True)
        remote=REMOTE+'/mature_repeat'
        command(f'mkdir -p {remote} && tar -xf - -C {remote}',input=pack(code))
        def execute(opt):
            if remaining()<5:return False
            todo=[r for r in jobs if not(where/r['tag']/(r['case']['id']+'.npz')).is_file()][:80]
            if not todo:return False
            transfer(where,MATURE/'native/weights',remote,lock,weights,parent,todo,opt.width,opt.port,limit_seconds=remaining())
            return True
        native_loop(execute,args,where)
        if len(list(where.glob('*/*.npz')))!=len(jobs):break
    from mature_repeat_grade import grade
    grade()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('register','run','grade'),default='run')
    p.add_argument('--width',type=int,default=3);p.add_argument('--port',type=int,default=27840)
    a=p.parse_args();run(a)
