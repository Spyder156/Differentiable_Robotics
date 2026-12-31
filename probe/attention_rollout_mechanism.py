"""Verify physical reset repeatability, first schedule differences and achieved perturbation dose."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import put,open_allowed


def sentinel():
    base=NATIVE/'raw/sentinel/spatial_t00_i19__stock.npz'
    rep=NATIVE/'raw/sentinel_repeat/spatial_t00_i19__stock.npz'
    if not rep.exists():return
    with np.load(base) as a,np.load(rep) as b:
        keys=['goal','initial','end','q','a','pi_ticks','seeds','proposals','plans','front_hash','wrist_hash']
        exact={k:bool(np.array_equal(a[k],b[k])) for k in keys}
        out=dict(exact=exact,original=digest(base.read_bytes()),repeat=digest(rep.read_bytes()),
                 first_plan_max_abs=float(abs(a['proposals'][0]-b['proposals'][0]).max()),
                 goals=[int(a['goal']),int(b['goal'])],steps=[int(a['steps']),int(b['steps'])])
    put(NATIVE/'sentinel_same_device.json',out)


def paired_rule(a,b,folder,cid):
    paths=[folder/(cid+'__'+arm+'.npz') for arm in (a,b)]
    with np.load(paths[0]) as p,np.load(paths[1]) as q:
        n=min(int(p['steps']),int(q['steps']))
        times=sorted(i for i in set(p['event_ticks'])^set(q['event_ticks']) if i<n)
        first=int(times[0]) if times else n
        checks=dict(initial=str(p['initial'])==str(q['initial']))
        for k in ('a','q','front_hash','wrist_hash'):
            end=first+int(k!='a')
            checks[k]=bool(np.array_equal(p[k][:end],q[k][:end]))
        ip=p['pi_ticks']<first;iq=q['pi_ticks']<first
        checks['issued_pi_plans']=bool(np.array_equal(p['proposals'][ip],q['proposals'][iq]))
        checks['issued_noise']=bool(np.array_equal(p['seeds'][ip],q['seeds'][iq]))
        confirmed=all(checks.values());first_action=np.flatnonzero(np.any(p['a'][:n]!=q['a'][:n],axis=1))
        return dict(id=cid,first_different_event=first if times else None,shared_controls=n,prefix=checks,
                    exact_before_choice=confirmed,first_different_action=int(first_action[0]) if len(first_action) else None,
                    pose_gap_at_four_ticks_mm=float(1000*np.linalg.norm(p['q'][first+4,:3]-q['q'][first+4,:3])) if times and first+4<=n else None,
                    left_goal=bool(p['goal']),right_goal=bool(q['goal']))


def calendars(stage):
    if not (NATIVE/'scores'/stage/'verified.json').is_file():return
    if not open_allowed('test'):return
    records=json.loads((NATIVE/'scores'/stage/'cases.json').read_text())
    names=sorted({r['arm'] for r in records});pairs=[]
    for i,a in enumerate(names):
        for b in names[i+1:]:
            if a.split('_',1)[1]==b.split('_',1)[1]:pairs.append((a,b))
    cases=sorted(set(r['id'] for r in records))
    data={}
    for a,b in pairs:
        rows=[paired_rule(a,b,NATIVE/'raw'/stage,c) for c in cases]
        data[a+'__'+b]=dict(cases=rows,total=len(rows),exact=sum(r['exact_before_choice'] for r in rows),
                             changed=sum(r['first_different_event'] is not None for r in rows),
                             discordant_goals=sum(r['left_goal']!=r['right_goal'] for r in rows))
    put(NATIVE/'scores'/stage/'calendar_audit.json',data)


def disturbances():
    if not open_allowed('disturbed') or not (NATIVE/'forks/disturbed/verified.json').is_file():return
    jobs=json.loads((NATIVE/'manifests/disturbed.json').read_text())['jobs'];groups=defaultdict(dict);out=[]
    for j in jobs:
        if j['arm']=='carry':
            c=j['case'];groups[c['group']][int(c['perturb'])]=c
    for name,arms in groups.items():
        for sign in (-1,1):
            p=arms[sign];q=arms[0];t=int(p['fork']);s=t-4
            path=lambda c:NATIVE/'raw/disturbed'/(c['id']+'__carry.npz')
            with np.load(path(p)) as a,np.load(path(q)) as b:
                n=min(len(a['a']),len(b['a']));pre=min(s,n)
                before={k:bool(np.array_equal(a[k][:pre+(k!='a')],b[k][:pre+(k!='a')])) for k in ('a','q','front_hash','wrist_hash')}
                common=min(t,n);k=max(0,common-pre)
                dx=a['a'][pre:common,0]-b['a'][pre:common,0]
                out.append(dict(group=name,sign=sign,first_pulse=s,candidate=t,shared_pulse_controls=k,reached_both=n>t,
                    exact_before_pulse=before,delta_submitted_x=dx.tolist(),delta_eef_xyz_mm=(1000*(a['q'][common,:3]-b['q'][common,:3])).tolist(),
                    achieved_relative_to_neutral_at_decision=k==4,goals=[bool(a['goal']),bool(b['goal'])]))
    put(NATIVE/'forks/disturbed/pulse_audit.json',dict(cases=out,total_pairs=len(out),full_exposure=sum(r['shared_pulse_controls']==4 for r in out)))


if __name__=='__main__':
    sentinel()
    for name in ('live','rolling','learned'):calendars(name)
    disturbances()
