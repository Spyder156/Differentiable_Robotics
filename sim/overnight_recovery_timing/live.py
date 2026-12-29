"""Live execution of independently frozen motor choices keyed by the actual arriving sensory bytes."""
import sys,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
def observation(x):
    h=hashlib.sha256();fields={}
    for name in ('rgb','wrist','q','prev','ticks','instruction'):
        if name=='instruction':payload=str(x[name]).encode('utf-8')
        else:
            arr=np.ascontiguousarray(x[name][-20:]);payload=arr.dtype.str.encode()+b'/'+str(tuple(arr.shape)).encode()+b'/'+arr.tobytes()
        fields[name]=hashlib.sha256(payload).hexdigest();h.update(name.encode()+b'/'+fields[name].encode()+b'\x00')
    return h.hexdigest(),fields

def prepare(root,model,lock_sha):
    assert sha(model/'decision_lock.json')==lock_sha;dec=json.loads((model/'decisions.json').read_text())
    lock=json.loads((model/'decision_lock.json').read_text());weights=sha(model/'decisions.json');assert weights in json.dumps(lock)
    rows=dec['rows'] if isinstance(dec,dict) else dec;index={r['id']:r for r in rows};assert len(index)==54
    lp=json.loads((root/'live_protocol.json').read_text());early=root.parent/'recovery_early';out=root/'live_inputs';out.mkdir(exist_ok=True)
    for k in lp['cases']:
        for stage,source in [('early',early),('late',root)]:
            with np.load(source/'exposed'/(k+'.npz')) as f:h,by=observation(f)
            for method in ('angle_true','direct_true'):
                value=index[k][stage+'_utilities'][method]
                dump(out/f'{k}_{method}_{stage}.json',dict(id=k,stage=stage,sensors=h,fields=by,utility=float(value),choice_lock=lock_sha,decisions=weights))
        for method in ('angle_true','direct_true'):
            early_go=(out/f'{k}_{method}_early.json');late_go=(out/f'{k}_{method}_late.json')
            derived='early_retry' if json.loads(early_go.read_text())['utility']>0 else 'late_retry' if json.loads(late_go.read_text())['utility']>0 else 'carry'
            assert derived==index[k]['choices'][method],(k,method,derived)
    src=(root/'inputs/code/recovery_native.py').read_text()
    old='begin=max(0,c["grasp"]-36)';new='begin=max(0,min(c["grasp"]-36,c["close"]-6-19))'
    was='if online is not None and t==c["decision"]:';becomes='if online is not None and go is None and t in (c["close"]-6,c["decision"]):'
    assert src.count(old)==src.count(was)==1
    (out/'live_native.py').write_text(src.replace(old,new).replace(was,becomes))
    dump(out/'manifest.json',dict(choice_lock=lock_sha,native=sha(out/'live_native.py'),upstream=sha(root/'inputs/code/recovery_native.py'),predeclared=sha(root/'live_protocol.json'),stage_cache={p.name:sha(p) for p in sorted(out.glob('*_*.json'))}))

def native(root):
    sys.path.insert(0,str(root/'live_inputs'))
    from live_native import trajectory
    roster=json.loads((root/'live_protocol.json').read_text());rows={v['id']:v for v in map(json.loads,(root/'test/cases.jsonl').read_text().splitlines())}
    meta=json.loads((root/'inputs/recovery/protocol.json').read_text())['tasks'];source={v['key']:v for v in json.loads((root/'inputs/protocol.json').read_text())['sources']}
    locks=json.loads((root/'live_inputs/manifest.json').read_text());assert locks['native']==sha(root/'live_inputs/live_native.py') and locks['predeclared']==sha(root/'live_protocol.json')
    out=root/'live';out.mkdir(exist_ok=True)
    for k in roster['cases']:
        row=rows[k];cond=source[row['case']]['targets'][row['target_idx']];m=meta[row['task_name']];nrow={x:y for x,y in row.items() if x!='source_close'}
        with np.load(root/'inputs/recovery/refs'/(row['task_name']+'.npz')) as f:ref={x:f[x] for x in f.files}
        for method in ('angle_true','direct_true'):
            record=[];p=out/(k+'_'+method+'.npz')
            def query(raw):
                t=int(raw['ticks'][-1]);stage='early' if t==row['early_decision'] else 'late';assert t==row[stage+'_decision']
                h,fields=observation(raw);cache=root/'live_inputs'/f'{k}_{method}_{stage}.json';assert locks['stage_cache'][cache.name]==sha(cache)
                saved=json.loads(cache.read_text());assert h==saved['sensors'] and fields==saved['fields'],(k,t,h)
                score=saved['utility'];rec=dict(stage=stage,tick=t,sensors=h,score=score,retry=score>0);record.append(rec);return rec
            trajectory(nrow,m,ref,cond,'live',p,online=query)
            assert 1<=len(record)<=2 and record[0]['stage']=='early' and (not record[0]['retry'] or len(record)==1)
            dump(p.with_suffix('.json'),dict(id=k,method=method,queries=record,native_sha=sha(p),lock=locks['choice_lock']))

def audit(root):
    early=root.parent/'recovery_early';summary=[]
    for info in sorted((root/'live').glob('*.json')):
        if info.name in ('verified.json',):continue
        rec=json.loads(info.read_text());k=rec['id'];q=rec['queries'];branch='early_retry' if q[0]['retry'] else 'late_retry' if len(q)>1 and q[-1]['retry'] else 'carry'
        ref=root/'test/branches'/(k+'_late_retry.npz') if branch=='late_retry' else early/'test/branches'/(k+('_decision.npz' if branch=='early_retry' else '_carry.npz'))
        p=info.with_suffix('.npz');assert sha(p)==rec['native_sha']
        with np.load(p) as a,np.load(ref) as b:
            checks={v:np.array_equal(a[v],b[v]) for v in ('initial','actions','q','frames','rgb','wrist','truth_positions','truth_grasp','truth_touch','truth_clauses','goal')}
            summary.append(dict(id=k,method=rec['method'],selected=branch,stages=[v['stage'] for v in q],native_success=bool(a['goal']),commands=len(a['actions']),checks=checks,reference_sha=sha(ref),native_sha=sha(p)))
    assert len(summary)==4
    dump(root/'live/verified.json',dict(actual_live_runs=4,exact_native_matches=sum(all(v['checks'].values()) for v in summary),rows=summary,execution='Live physical sensor SHA matched per-stage frozen score cache. Later file opened only after early wait. No online neural forward.'))
if __name__=='__main__':
    mode=sys.argv[1];r=Path(sys.argv[2]);prepare(r,Path(sys.argv[3]),sys.argv[4]) if mode=='prepare' else native(r) if mode=='native' else audit(r)
