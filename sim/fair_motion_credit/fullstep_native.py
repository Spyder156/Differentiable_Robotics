"""Compare the retained 240-update heads to their actual source-selected initial policies."""
import hashlib
import json
from pathlib import Path
import numpy as np
from dispatch import REMOTE,command,pack
from protocol import ROOT,digest,record
from whole_dispatch import transfer
from whole_grade import trace,comparison,profile
from prefix_audit import before


def run(out,width,port):
    native=out/'native';native.mkdir(exist_ok=True)
    w=json.loads((out/'models/weights_lock.json').read_text());roster=json.loads((out/'roster.json').read_text())
    todo=[j for j in roster if not(native/j['tag']/(j['case']['id']+'.npz')).is_file()][:80]
    if not todo:return False
    code={n:(ROOT/'source/producer'/n).read_bytes() for n in ('collect.py','pixel_model.py','prior_actor.py')}
    for n in ('whole.py','runtime.py'):code[n]=Path(__file__).with_name(n).read_bytes()
    lock=native/'deployment_lock.json';record(lock,dict(roster=digest(out/'roster.json'),weight_lock=digest(out/'models/weights_lock.json'),
        code={n:hashlib.sha256(v).hexdigest()for n,v in code.items()}),True)
    sub=REMOTE+'/fullstep_native';command(f'mkdir -p {sub} && tar -xf - -C {sub}',input=pack(code))
    transfer(native,out/'models',sub,lock,w['selected'],w['parent'],todo,width,port)
    return True


def analyze(out):
    roster=json.loads((out/'roster.json').read_text())
    arms={};files={}
    early=ROOT/'native';native=out/'native'
    locks={n:digest((early if n in ('initial_turn','initial_direct','fixed10')else native)/'deployment_lock.json')
           for n in ('initial_turn','initial_direct','fixed10','full_turn','full_direct')}
    for r in roster:
        c=r['case'];id=c['id']
        for name,tag,dir in [(r['tag'],r['tag'],native),('initial_direct','joint_binary_direct_11',early),
                ('initial_turn','joint_binary_turn_11',early),('fixed10','fixed10',early)]:
            if id in arms.setdefault(name,{}):continue
            p=dir/tag/(id+'.npz');job=dict(r,tag=tag)
            arms[name][id]=trace(p,job,locks[name]);files[name+'/'+id]=p
    result={};prefix={}
    for a,b in [('full_turn','initial_turn'),('full_direct','initial_direct'),('full_turn','full_direct'),
                ('full_turn','fixed10'),('full_direct','fixed10'),('initial_turn','initial_direct')]:
        key=a+'_vs_'+b;result[key]={}
        for group,ids in [('all',list(arms[a])),('familiar',[i for i in arms[a] if not i.startswith('10_')]),
                          ('long',[i for i in arms[a] if i.startswith('10_')])]:
            result[key][group]=comparison(arms[a],arms[b],ids)
        vals=[]
        for id in arms[a]:
            with np.load(files[a+'/'+id]) as x,np.load(files[b+'/'+id]) as y:val=before(x,y)
            vals.append(val)
        prefix[key]=dict(exact=sum(v['exact']for v in vals),applied_and_plan_exact=sum(v['control_exact']for v in vals),
                         genuinely_different_schedules=sum(v['boundary_diverged']for v in vals),n=len(vals))
    record(out/'summary.json',dict(physical_new=160,reused_exact_original_reference=240,comparisons=result,prefix=prefix,
          arms={k:profile(list(v.values()))for k,v in arms.items()},native_receipts=digest(native/'transport.jsonl')))
    print(out/'summary.json')
