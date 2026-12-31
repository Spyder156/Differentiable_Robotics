"""Verify channelwise commands, reference parity and physical outcomes for the jaw factorial."""
import argparse
import json
import numpy as np
from enrich import ROOT,OUT,ARMS,digest,record
from report import interval,contrast
from phase import advance

def row(c,wire):
    arr=[];bank=None;normal=None;F=c['event'];pre={};endpoints=[];budget=[];checks=[];reference={}
    for arm in ARMS:
        f=OUT/'branches'/(c['id']+'_'+arm+'.npz');assert digest(f)==wire['branches/'+f.name]['sha']
        with np.load(f)as z:
            assert str(z['lock'])==digest(OUT/'enrollment_lock.json') and int(z['event'])==F and bool(z['reached'])
            a=z['a'];q=z['q'];prev=z['prev'];n=len(a);launch=z['launch'];queue=z['proposal']
            assert n==int(z['steps']) and n>=F and np.array_equal(launch,np.arange(0,n,10))
            assert int(z['goal'])==int(z['clauses'][-1].all())
            assert np.array_equal(a[:-1],prev[1:]) and not prev[0].any()
            fast=np.arange(n)%10;phase_a=z['phase_arm'];phase_j=z['phase_jaw'];da=z['speed_arm'];dj=z['speed_jaw']
            for kind,phase,speed in [('arm',phase_a,da),('jaw',phase_j,dj)]:
                expected=np.ones(n);expected[F:F+4]=0 if arm=='hold'else .5 if arm in ('both_slow',kind+'_slow')else 1
                assert np.array_equal(speed,expected) and not phase[launch].any()
                nonregular=fast!=0;assert np.array_equal(phase[nonregular],np.roll(phase+speed,1)[nonregular])
            common=(fast==phase_a)&(fast==phase_j)&(da==1)&(dj==1)
            ii=np.flatnonzero(common);assert np.array_equal(a[ii],queue[ii//10,fast[ii]])
            for t in np.flatnonzero(~common):
                au,_=advance(queue[t//10],phase_a[t],da[t],prev[t]);ju,_=advance(queue[t//10],phase_j[t],dj[t],prev[t])
                assert np.array_equal(a[t,:6],au[:6]) and a[t,6]==ju[6]
            keys={k:z[k][:F+1]for k in ('physics','front_hash','wrist_hash','q','prev')}
            keys.update(a=a[:F],queue=queue[launch<F],held=z['held'],delta=z['delta'],axis=z['axis'],front=z['front'],wrist=z['wrist'])
            if arm=='normal':
                bank=keys;normal=a.copy()
                with np.load(ROOT/c['split']/'branches'/(c['scene']+'_uniform_normal.npz'))as ref:
                    for k in ('a','q','prev','launch','proposal','front_hash','wrist_hash','end','goal'):
                        reference[k]=bool(np.array_equal(ref[k],z[k]))
            else:pre[arm]=[k for k in bank if not np.array_equal(bank[k],keys[k])]
            over=min(F+4,len(normal),n);dif=a[F:over]-normal[F:over];targets=z['targets']
            nxt=F-F%10+10;qr_end=min(nxt,len(normal),n);queued_diff=a[F:qr_end]-normal[F:qr_end]
            old_jaw=z['held'][F%10:F%10+4,6];reversals=np.flatnonzero(np.diff(np.r_[prev[F,6],old_jaw]))
            actual_trigger=(len(reversals)>0 and int(reversals[0])==c['offset'] and int(old_jaw[reversals[0]])==c['next_jaw']) if c['tag']=='flip' else len(reversals)==0
            gr=z['grasp'][:,targets];height=z['rise'][:,targets]
            checks.append(dict(arm=arm,steps=n,calls=len(launch),differing_arm_pulse_ticks=int(np.any(dif[:,:6]!=0,axis=1).sum()),
                    differing_jaw_pulse_ticks=int(np.sum(dif[:,6]!=0)),differing_jaw_until_requery=int(np.sum(queued_diff[:,6]!=0)),
                    differing_arm_until_requery=int(np.sum(np.any(queued_diff[:,:6]!=0,axis=1))),trigger_reproduced=bool(actual_trigger),held_lift=bool((gr&(height>.025)).any()),goal=int(z['goal'])))
        endpoints.append(checks[-1]['goal']);budget.append([n,len(launch)])
    if not any(pre.values()):
        assert checks[2]['differing_jaw_until_requery']==0 and checks[3]['differing_arm_until_requery']==0
    return dict(**c,goals=endpoints,budgets=budget,strict=not any(pre.values()) and all(r['trigger_reproduced']for r in checks),sensor_exact=not any(pre.values()),actual_trigger=all(r['trigger_reproduced']for r in checks),zero_reference=reference,prefix_diffs=pre,actual=checks)

def summarize(rows):
    out={'cases':len(rows),'unique_starts':len(set(c['scene']for c in rows)),'strict':sum(c['strict']for c in rows),'sensor_exact':sum(c['sensor_exact']for c in rows),'actual_trigger_reproduced':sum(c['actual_trigger']for c in rows),
        'same_normal_reproduction':{k:sum(c['zero_reference'][k]for c in rows)for k in rows[0]['zero_reference']}}
    for tag,subset in [('all',rows),('flip',[c for c in rows if c['tag']=='flip']),('stable',[c for c in rows if c['tag']=='stable']),
                       ('source',[c for c in rows if c['split']!='test']),('heldout',[c for c in rows if c['split']=='test']),
                       ('heldout_flip',[c for c in rows if c['split']=='test'and c['tag']=='flip']),('heldout_stable',[c for c in rows if c['split']=='test'and c['tag']=='stable'])]:
        subset=[c for c in subset if c['strict']]
        if not subset:continue
        g=np.asarray([c['goals']for c in subset]);group=np.asarray([c['suite']+str(c['task'])for c in subset])
        mu=g[:,1]-g[:,2]-g[:,3]+g[:,0]
        out[tag]=dict(n=len(g),any_different=int(np.ptp(g,axis=1).sum()),
             controls={key:contrast(g[:,k],g[:,0],group)for k,key in enumerate(ARMS)},
             paid_queries=np.asarray([c['budgets']for c in subset]).sum(0).tolist(),
             changed_jaw_vs_normal_during_pulse={k:sum(c['actual'][i]['differing_jaw_pulse_ticks']>0 for c in subset)for i,k in enumerate(ARMS)},
             changed_jaw_before_next_requery={k:sum(c['actual'][i]['differing_jaw_until_requery']>0 for c in subset)for i,k in enumerate(ARMS)},
             changed_arm_vs_normal_during_pulse={k:sum(c['actual'][i]['differing_arm_pulse_ticks']>0 for c in subset)for i,k in enumerate(ARMS)},
             arm_under_slow_jaw=contrast(g[:,1],g[:,3],group),jaw_under_slow_arm=contrast(g[:,1],g[:,2],group),
             additive_interaction=dict(estimate=float(mu.mean()),task_ci=interval(mu,group)))
    return out

def verify(partial):
    roster=json.loads((OUT/'enrollment.json').read_text());wire={r['name']:r for r in map(json.loads,(OUT/'transport.jsonl').read_text().splitlines())}
    rows=[]
    for c in roster:
        if all('branches/'+c['id']+'_'+k+'.npz'in wire for k in ARMS):rows.append(row(c,wire))
        elif not partial:raise RuntimeError('Incomplete '+c['id'])
    if rows:
        record(OUT/'verified_cases.json',rows);s=summarize(rows);s['registered']=len(roster);s['all_starts']=json.loads((OUT/'all_starts.json').read_text())
        record(OUT/('progress.json'if partial else'summary.json'),s)
    return len(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args();print(verify(a.partial))
