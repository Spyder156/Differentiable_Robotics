"""Replay every native control and check the full physical/rendered pairing."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import numpy as np
from phase import advance
from register import H,ROOT,arms,cases,seal,sha


def check(path,lock):
    with np.load(path)as z:
        assert str(z['lock'])==lock
        t=int(z['steps']);actual=z['a'];prev=z['prev'];calls=z['launch'];plan=z['proposal']
        assert calls[0]==0 and len(z['q'])==len(z['clauses'])==len(z['wrist_hash'])==len(z['front_hash'])==t+1
        assert not prev[0].any() and np.array_equal(prev[1:],actual[:-1]) and len(actual)==t
        assert len(plan)==len(calls) and int(z['goal'])==z['clauses'][-1].all()
        assert (np.abs(actual[:,6])==1).all() and np.abs(actual[:,:6]).max()<=1.000001
        if 'queue_margin' in z:
            group,native_mode='geom','dynamic'
        elif 'stage' in z:
            group,native_mode='fixed','dynamic'
        else:
            group,native_mode=str(z['arm']).split('-',1)
        for block in range((t+19)//20):
            cy=calls[calls//20==block]%20
            assert cy[0]==0 and len(cy)<=2 and ((block+1)*20>t or len(cy)==2)
            if len(cy)==2:assert (5<=cy[1]<=15 if group=='geom'else cy[1]==10)
        idx=np.searchsorted(calls,np.arange(t),side='right')-1
        phase=z['phase'];rate=z['advance'];assert np.all(phase[calls]==0)
        wall_age=np.arange(t)-calls[idx]
        nominal=plan[idx,wall_age]
        arm_changed=np.max(np.abs(actual[:,:6]-nominal[:,:6]),axis=1)>1e-7
        jaw_changed=actual[:,6]!=nominal[:,6]
        normal=(rate==1)&(phase%1==0)
        assert np.array_equal(actual[normal],plan[idx[normal],phase[normal].astype(int)])
        for j in np.flatnonzero(~normal):assert np.array_equal(actual[j],advance(plan[idx[j]],phase[j],rate[j],prev[j])[0])
        nonlaunch=~np.isin(np.arange(t),calls)
        assert np.array_equal(phase[nonlaunch],np.roll(phase+rate,1)[nonlaunch])
        offer=z['offer'];choice=z['choice'];assert np.array_equal(offer,choice!=-1)
        if native_mode in ('normal','slow','hold'):
            assert (choice[offer]==('normal','slow','hold').index(native_mode)).all()
        else:assert np.array_equal(choice[offer],np.argmax(z['utility'][offer],axis=1))
        preempted=0;ended=0
        for number,(launch,end)in enumerate(zip(calls,np.r_[calls[1:],t])):
            expected=np.ones(end-launch);sel=np.flatnonzero(offer[launch:end])
            due=3+number%3
            assert np.array_equal(sel,np.asarray([due] if due<end-launch else [],int))
            if due>=end-launch:
                if end<t:preempted+=1
                else:ended+=1
            if len(sel):j=int(sel[0]);expected[j:min(j+4,len(expected))]=(1.,.5,0.)[choice[launch+j]]
            assert np.array_equal(rate[launch:end],expected)
        targets=z['targets'];grasp=z['grasp'][:,targets];rise=z['rise'][:,targets]
        return dict(id=str(z['id']),suite=str(z['suite']),task=int(z['task']),layout=int(z['layout']),arm=str(z['arm']),
            success=int(z['goal']),steps=t,calls=len(calls),opportunities=int(offer.sum()),preempted_by_query=preempted,ended_before_offer=ended,slow=int((choice==1).sum()),
            hold=int((choice==2).sum()),active_ticks=int((rate!=1).sum()),halved_ticks=int((rate==.5).sum()),
            early_offers=int(offer[:20].sum()),early_non_normal=int(np.sum(choice[:20]>0)),
            padded_history_offers=int(offer[:11].sum()),padded_history_non_normal=int(np.sum(choice[:11]>0)),
            temporal_aux_evaluations=int(np.isfinite(z['score']).sum()),
            differs_from_same_plan_wall_age_arm_ticks=int(arm_changed.sum()),differs_from_same_plan_wall_age_jaw_ticks=int(jaw_changed.sum()),
            same_plan_arm_and_jaw_differ_ticks=int((arm_changed&jaw_changed).sum()),same_plan_jaw_only_ticks=int((~arm_changed&jaw_changed).sum()),
            actual_applied_jaw_transitions=int(np.sum(np.diff(actual[:,6])!=0)),
            held_ticks=int((rate==0).sum()),phase_integral=float(rate.sum()),targets=len(targets),
            grasp=int(grasp.any())if len(targets)else None,lift=int((grasp&(rise>.025)).any())if len(targets)else None,
            clauses=int(np.any(z['clauses'],axis=0).sum()),initial=str(z['initial']),q0_hash=z['q'][0].tobytes().hex(),
            front0=str(z['front_hash'][0]),wrist0=str(z['wrist_hash'][0]),terminal=str(z['end']),sha256=sha(path))


def comparison(a,b):
    def score(rows):
        return dict(trials=len(rows),success=sum(r['success']for r in rows),queries=sum(r['calls']for r in rows),
            steps=sum(r['steps']for r in rows),calls_per_100=round(100*sum(r['calls']for r in rows)/sum(r['steps']for r in rows),4),
            with_target=sum(r['targets']>0 for r in rows),target_lifts=sum(r['lift'] or 0 for r in rows),
            same_plan_different_arm_ticks=sum(r['differs_from_same_plan_wall_age_arm_ticks']for r in rows),
            same_plan_different_jaw_ticks=sum(r['differs_from_same_plan_wall_age_jaw_ticks']for r in rows),
            opportunities=sum(r['opportunities']for r in rows),preempted_by_query=sum(r['preempted_by_query']for r in rows),ended_before_offer=sum(r['ended_before_offer']for r in rows),slows=sum(r['slow']for r in rows),holds=sum(r['hold']for r in rows))
    delta=np.asarray([x['success']-y['success'] for x,y in zip(a,b)])
    cluster=np.asarray([x['suite']+'_'+str(x['task'])for x in a]);names=sorted(set(cluster))
    rng=np.random.default_rng(20261231);by=np.asarray([np.mean(delta[cluster==s])for s in names])
    sampled=by[rng.integers(0,len(names),(10000,len(names)))].mean(1)
    ids=[x['id']for x,y in zip(a,b)if x['success']!=y['success']]
    return dict(treatment=score(a),reference=score(b),gains=int((delta>0).sum()),losses=int((delta<0).sum()),
                discordant=ids,paired_task_mean=float(by.mean()),ci=np.quantile(sampled,[.025,.975]).tolist())


def summarize(groups):
    rows=[]
    for g in groups:
        stage=ROOT/g
        lock=sha(stage/'lock.json');record=json.loads((stage/'collected.json').read_text());assert lock==record['lock']
        transfer={r['name']:r['sha']for l in (stage/'transport.jsonl').read_text().splitlines()if(r:=json.loads(l))}
        assert record['transport']==sha(stage/'transport.jsonl')
        paths=sorted((stage/'branches').glob('*.npz'))
        assert len(paths)==record['count']
        for p in paths:
            r=check(p,lock);assert transfer[str(p.relative_to(stage))]==r['sha256'];rows.append(r)
    rows_by=defaultdict(dict)
    for r in rows:rows_by[r['arm']][r['id']]=r
    ref=rows_by.get('fixed-normal',{})
    mismatches=[];contrasts={}
    for name,bank in rows_by.items():
        ids=sorted(set(ref)&set(bank))
        for i in ids:
            different=[k for k in ('initial','q0_hash','front0','wrist0')if bank[i][k]!=ref[i][k]]
            if different:mismatches.append(dict(id=i,arm=name,different=different))
        if name=='fixed-normal':continue
        for comparator in ('fixed-normal','geom-normal','fixed-uniform11','fixed-weighted11','geom-weighted11'):
            if comparator not in rows_by or name==comparator:continue
            bas=rows_by[comparator]
            for slice_ in ('all','familiar','long','newforpace'):
                use=[i for i in sorted(set(bank)&set(bas))if slice_=='all' or
                     (slice_=='familiar'and bank[i]['suite']!='10')or(slice_=='long'and bank[i]['suite']=='10')or
                     (slice_=='newforpace'and bank[i]['suite']!='10'and bank[i]['task']>=6)]
                if use: contrasts[f'{name}__{comparator}__{slice_}']=comparison([bank[i]for i in use],[bas[i]for i in use])
    return dict(rows=rows,reset_mismatches=mismatches,groups=groups,comparisons=contrasts)


def sentinel():
    p=next((ROOT/'sentinel/branches').glob('*.npz'))
    before=H/'fair_motion/native/final/9600/trials/fixed_11_live/spatial_t00_i18_nominal.npz'
    with np.load(p)as n,np.load(before)as old:
        tests={k:np.array_equal(n[k][:len(old[j])],old[j])for k,j in [('a','a'),('q','q'),('launch','launch'),
               ('proposal','proposal'),('front_hash','img'),('wrist_hash','wrist_img')]}
        tests.update(initial_fingerprint=str(n['initial'])==old['start'][0],goal=int(n['goal'])==bool(old['success']),steps=int(n['steps'])==int(old['steps']))
        assert all(tests.values()),tests
        seal(ROOT/'sentinel/parity.json',dict(prior=sha(before),native=sha(p),ticks=int(n['steps']),same={k:bool(v)for k,v in tests.items()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('groups',nargs='+');p.add_argument('--out',default='native_report')
    a=p.parse_args();sentinel()
    report=summarize(a.groups);seal(ROOT/(a.out+'.json'),report)
