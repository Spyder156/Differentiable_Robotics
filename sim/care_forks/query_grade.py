"""Audit the same paid query, the attained plan phase, and official terminal returns."""
import json
import numpy as np
from query_phase import OUT,ARMS
from study import record,digest,ROOT
from report import contrast,interval
from release import advance

def verify():
    roster=json.loads((OUT/'roster.json').read_text());receipt=json.loads((OUT/'native_complete.json').read_text());wire={r['name']:r for r in map(json.loads,(OUT/'transport.jsonl').read_text().splitlines())}
    rows=[]
    for c in roster[:receipt['completed']]:
        base=None;metrics=[];mismatch={}
        for k,arm in enumerate(ARMS):
            f=OUT/'branches'/(c['id']+'_'+arm+'.npz');assert digest(f)==wire['branches/'+f.name]['sha']
            with np.load(f)as z:
                assert str(z['arm'])==arm and str(z['lock'])==receipt['runtime'];n=int(z['steps']);t=int(z['fork']);due=int(z['due']);late=arm.endswith('late')
                a=z['a'];prev=z['prev'];la=z['launch'];plans=z['proposal'];phase=z['phase'];speed=z['speed']
                assert np.array_equal(prev[1:],a[:-1]) and int(z['goal'])==int(z['clauses'][-1].all())
                expected=set(range(0,n,10))
                if late and due>=0:
                    expected.discard(due)
                    if due+2<n:expected.add(due+2)
                assert np.array_equal(sorted(expected),la)
                rate=np.ones(n)
                if t>=0 and arm.startswith('slow'):rate[t:t+4]=.5
                assert np.array_equal(speed,rate)
                ix=np.arange(n);inds=np.searchsorted(la,ix,side='right')-1;carry=~np.isin(ix,la)
                assert not phase[la].any() and np.array_equal(np.roll(phase+speed,1)[carry],phase[carry])
                simple=(phase==phase.astype(int))&(speed==1)
                ii=np.flatnonzero(simple);assert np.array_equal(a[ii],plans[inds[ii],phase[ii].astype(int)])
                for j in np.flatnonzero(~simple):assert np.array_equal(a[j],advance(plans[inds[j]],phase[j],speed[j],prev[j])[0])
                paid=due+2*late if due>=0 else -1;attained=float(phase[paid-1]+speed[paid-1])if 0<paid<n else None
                if attained is not None:assert attained=={'normal_grid':10.,'slow_grid':8.,'normal_late':12.,'slow_late':10.}[arm]
                end=t if t>=0 else n;pre={m:z[m][:end+1]for m in ('physics','front_hash','wrist_hash','q')}
                pre.update(a=a[:end],prev=prev[:end+1],launch=la[la<end],proposal=plans[la<end])
                if t>=0:pre.update({s:z[s]for s in ('held','delta','axis','front','wrist','mixed')})
                if base is None:base=pre
                else:
                    differences=[m for m in set(pre)|set(base)if m not in pre or m not in base or not np.array_equal(pre[m],base[m])]
                    if differences:mismatch[arm]=differences
                metrics.append(dict(fork=t,goal=int(z['goal']),steps=n,calls=len(la),first_requery=paid,phase_before_query=attained))
        rows.append(dict(**c,metrics=metrics,strict=not mismatch and metrics[0]['fork']>=0,prefix_differences=mismatch))
    result=dict(registered=len(roster),completed=len(rows),strict=sum(r['strict']for r in rows),all_cases=rows)
    for title,take in [('all',rows),('strict',[r for r in rows if r['strict']]),('short',[r for r in rows if r['strict']and r['suite']!='10']),('long',[r for r in rows if r['strict']and r['suite']=='10'])]:
        if not take:continue
        y=np.asarray([[m['goal']for m in r['metrics']]for r in take]);groups=np.array([r['suite']+str(r['task'])for r in take]);inter=y[:,3]-y[:,2]-y[:,1]+y[:,0]
        result[title]=dict(n=len(take),counts=y.sum(0).tolist(),calls=np.sum([[m['calls']for m in r['metrics']]for r in take],0).tolist(),
            controls=np.sum([[m['steps']for m in r['metrics']]for r in take],0).tolist(),slow_on_grid=contrast(y[:,1],y[:,0],groups),
            slow_when_late=contrast(y[:,3],y[:,2],groups),rescheduling_while_slow=contrast(y[:,3],y[:,1],groups),interaction=float(inter.mean()),interval=interval(inter,groups))
    record(OUT/'summary.json',result);return result
if __name__=='__main__':verify()
