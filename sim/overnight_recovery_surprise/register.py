"""Freeze the two unannounced dynamical interventions at precisely the same registered physical states."""
from pathlib import Path
import hashlib,json,sys,time
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
def register(timing,r):
    r.mkdir(exist_ok=True,parents=True);(r/'code').mkdir(exist_ok=True)
    if (r/'protocol.json').exists():return
    prior=[json.loads(v) for v in (timing/'cases.jsonl').read_text().splitlines()]
    rows=[]
    for x in prior:
        if x['mode']=='nominal':
            for mode in ('slick','slip'):rows.append(dict(x,mode=mode,id=x['group']+'_'+mode))
    assert len(rows)==60
    for s,n in [('cal',24),('test',36)]:
        q=r/s;q.mkdir(exist_ok=True);sub=[x for x in rows if x['split']==s];assert len(sub)==n
        (q/'cases.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in sub))
    (r/'cases.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rows))
    src=timing/'inputs/code/recovery_native.py';g=src.read_text()
    replace={'begin=max(0,c["grasp"]-36)':'begin=max(0,min(c["grasp"]-36,c["close"]-6-19))',
             'go=target_time(c,arm) if arm in ("early","decision","late") else None':'go=c["close"]-6 if arm=="early_retry" else c["decision"] if arm=="late_retry" else target_time(c,arm) if arm in ("early","decision","late") else None',
             'if t in [target_time(c,a) for a in ("early","decision","late")]:':'if t in [c["close"]-6]+[target_time(c,a) for a in ("early","decision","late")]:'}
    for a,b in replace.items():assert g.count(a)==1;g=g.replace(a,b)
    (r/'code/surprise_native.py').write_text(g)
    put(r/'protocol.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),cal=24,test=36,new_futures=180,early=r'close - 6',late='original source decision',cases=sha(r/'cases.jsonl'),parents={'timing':sha(timing/'protocol.json'),'early':sha(timing.parent/'recovery_early/protocol.json')},
        old_native=sha(src),new_native=sha(r/'code/surprise_native.py'),untouched_force=sha(timing/'inputs/code/collect.py'),collector=sha(Path(__file__).with_name('run_native.py')),patch=replace,
        design='At every predeclared task and layout add unannounced native slick and slip. Same seed, object pose, source commands, task and phase as static nominal sibling. Physical.force receives the unchanged canonical condition including original late source decision even on early-retry routes. Slick friction changes just before source close through late decision + 3. Slip friction changes after the annotated grasp and an actual force briefly pushes target. Compare all nominal early sensor vectors and commands empirically. No perturbation flag enters gates. Three real terminal futures provide one-retry optimal stopping, excluding any new test labels from fitting.'))
if __name__=='__main__':register(Path(sys.argv[1]),Path(sys.argv[2]))
