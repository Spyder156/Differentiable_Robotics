"""Remove target-conditioned timing while preserving durations drawn from the deployed source clock."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dispatch import ROOT,REMOTE,pack,command
from protocol import digest,record
from whole_dispatch import transfer
from whole_grade import trace,comparison,profile
from prefix_audit import before


def setup():
    root=ROOT/'fullstep/duration';root.mkdir(parents=True,exist_ok=True)
    c=lambda suite,task,init:dict(id=f'{suite}_t{task:02d}_i{init:02d}_nominal',suite=suite,task=task,init=init,dy=0.,
       exposure='heldout_long' if suite=='10' else 'familiar',disturbance='nominal')
    source=[c(s,t,i) for t in (0,4) for i in (7,36) for s in ('spatial','object','goal')]
    targets=[c(s,t,i) for t in (0,4) for i in (18,34) for s in ('spatial','object','goal','10')]
    record(root/'source_cases.json',source,True);record(root/'target_cases.json',targets,True)
    spec=dict(source=digest(root/'source_cases.json'),analysis=digest(root/'target_cases.json'),
        parents=digest(ROOT/'fullstep/models/weights_lock.json'),source_paths=24,target_paths=32,
        timing='Separately run each genuine full-240 step clock from reset on twelve source scenes, six familiar instructions at layouts7/36. Only its actual query intervals in this native rollout enter the donor scheduler. Tabulate all paid queries, terminal truncations, interval distribution, and compare with its existing off-policy threshold-calibration tape distribution. Do not use an outcome, task stage, action, image or hidden state from the donor to make a target decision. Exclude only an interval tape with zero complete intervals from donation, retain its true cost in the denominator.',
        target='Enroll task indexes0 and4 of all four suites, layouts18 and34: 16 physical starts and both full-step motors. Index the sorted nonempty source tapes by SHA256 of duration-native-v1/clock-mode/target-ID, then rotate its interval sequence by successive deterministic hash bits and repeat cyclically. At each renewal, use the identical target sensor-driven parent motor to produce its actions. Both externally clocked arms have the same min3/max20 opportunities. Report realized query counts and same expected-cost contrasts, with each corresponding full-step live exploratory policy already registered on precisely these 16 states; never match by target rewards.')
    record(root/'registration.json',spec,True)
    return root


def schedule(root,stage):
    w=json.loads((ROOT/'fullstep/models/weights_lock.json').read_text());cases=json.loads((root/(stage+'_cases.json')).read_text())
    source=[];eligible={};rates={}
    if stage=='target':
        for tag in ('full_turn','full_direct'):
            pool=[]
            for c in json.loads((root/'source_cases.json').read_text()):
                p=root/'source'/tag/(c['id']+'.npz')
                with np.load(p) as z:
                    intervals=np.diff(z['launch']).astype(int).tolist()
                    assert all(3<=v<=20 for v in intervals)
                    pool.append(dict(id=c['id'],steps=int(z['steps']),calls=len(z['launch']),intervals=intervals,sha=digest(p)))
            eligible[tag]=[r for r in pool if len(r['intervals'])]
            rates[tag]=pool
    for c in cases:
        for tag in ('full_turn','full_direct'):
            donor=None;donor_id=None
            if stage=='target':
                pool=eligible[tag];raw=hashlib.sha256(('duration-native-v1/'+tag+'/'+c['id']).encode()).digest()
                ix=int.from_bytes(raw[:8],'big')%len(pool);tape=pool[ix];ds=tape['intervals']
                rotation=int.from_bytes(raw[8:16],'big')%len(ds);donor=ds[rotation:]+ds[:rotation];donor_id=tape['id']
            source.append(dict(tag=tag,model=tag,case=c,donor=donor,donor_id=donor_id))
    return source,rates,w


def measure(root,stage,a):
    out=root/stage;out.mkdir(exist_ok=True)
    shape,rates,w=schedule(root,stage);record(out/'roster.json',shape,True)
    if rates:record(out/'native_donors.json',rates,True)
    lock=out/'deployment_lock.json';code={k:(ROOT/'source/producer'/k).read_bytes()for k in ('collect.py','pixel_model.py','prior_actor.py')}
    for n in ('whole.py','runtime.py'):code[n]=Path(__file__).with_name(n).read_bytes()
    record(lock,dict(roster=digest(out/'roster.json'),parents=w['selected'],registration=digest(root/'registration.json'),
         code={k:hashlib.sha256(v).hexdigest()for k,v in code.items()}),True)
    todo=[j for j in shape if not(out/j['tag']/(j['case']['id']+'.npz')).is_file()]
    if not todo:return
    remote=REMOTE+'/duration';command(f'mkdir -p {remote} && tar -xf - -C {remote}',input=pack(code))
    transfer(out,ROOT/'fullstep/models',remote,lock,w['selected'],w['parent'],todo,a.width,a.port)
    return True


def result(root):
    target=root/'target';original=ROOT/'fullstep/native';full_lock=digest(original/'deployment_lock.json')
    cases=json.loads((target/'roster.json').read_text());groups={}
    for tag in ('full_direct','full_turn'):
        direct={};donor={};check=[]
        for row in cases:
            if row['tag']!=tag:continue
            id=row['case']['id'];p=original/tag/(id+'.npz');q=target/tag/(id+'.npz')
            direct[id]=trace(p,dict(row,donor=None),full_lock);donor[id]=trace(q,row,digest(target/'deployment_lock.json'))
            with np.load(p)as x,np.load(q)as y:check.append(before(x,y))
        groups[tag]=dict(live_vs_donor=comparison(direct,donor,sorted(direct)),strict_prefix=sum(x['exact']for x in check),
                         equal_prechoice_plans=sum(x['control_exact']for x in check))
    record(root/'summary.json',dict(registration=digest(root/'registration.json'),source_tapes=digest(target/'native_donors.json'),
                           new_physical_source=24,new_physical_target=32,groups=groups,source_receipt=digest(root/'source/transport.jsonl'),
                           target_receipt=digest(target/'transport.jsonl')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--port',type=int,default=27840)
    p.add_argument('--width',type=int,default=3);a=p.parse_args();root=setup()
    if a.run:
        from resume import native_loop
        for stage in ('source','target'):native_loop(lambda opt:measure(root,stage,opt),a,root/stage)
        result(root)
