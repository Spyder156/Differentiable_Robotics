"""Generate both causal histories from one untouched carry prefix and three real native motion branches."""
import hashlib,json,shutil,sys,time
from pathlib import Path
import numpy as np
from surprise_native import trajectory
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def drop(p,x):
    t=p.with_suffix('.part');t.write_text(json.dumps(x,sort_keys=True));t.replace(p)
def run(r,split,stage,shard,n):
    b=r/split;assert (r/'registered.json').exists();rows=[json.loads(x) for x in (b/'cases.jsonl').read_text().splitlines()]
    meta=json.loads((r/'inputs/recovery/protocol.json').read_text())['tasks'];sources={k['key']:k for k in json.loads((r/'inputs/protocol.json').read_text())['sources']}
    for row in rows[shard::n]:
        k=row['id'];m=meta[row['task_name']];c=sources[row['case']]['targets'][row['target_idx']];rn={a:v for a,v in row.items() if a!='source_close'};mark=b/'receipts'/(k+'.json')
        assert row['early_decision']==c['close']-6 and row['late_decision']==c['decision']
        with np.load(r/'inputs/recovery/refs'/(row['task_name']+'.npz')) as f:ref={key:f[key] for key in f.files}
        while shutil.disk_usage(r).free<9*1024*1024:time.sleep(1)
        if stage=='prefix':
            if mark.exists():continue
            raw=b/'tmp'/(k+'.npz');trajectory(rn,m,ref,c,'prefix',raw);digest={}
            with np.load(raw) as f:
                expected=json.loads(str(f['prefix_hash']));initial=str(f['initial'])
                for when in ('early','late'):
                    t=row[when+'_decision'];end=min(int(f['ticks'][-1]),t);ix=np.flatnonzero((f['ticks']>end-20)&(f['ticks']<=end));assert np.array_equal(f['ticks'][ix],np.arange(end-19,end+1))
                    data={a:f[a][ix] for a in ('rgb','wrist','q','prev','ticks')};data.update(id=k,instruction=f['instruction'],decision=t)
                    assert np.array_equal(data['prev'],ref['action'][data['ticks']-1])
                    p=b/when/(k+'.npz');tmp=p.with_suffix('.part')
                    with tmp.open('wb') as o:np.savez_compressed(o,**data)
                    tmp.replace(p);digest[when]=dict(sha=sha(p),eligible=end==t,decision=t,last=end)
            raw.unlink();drop(mark,dict(phases=digest,initial=initial,expected=expected))
        elif stage=='branches':
            expected=json.loads(mark.read_text())['expected']
            for arm in ('carry','early_retry','late_retry'):
                p=b/'private'/(k+'_'+arm+'.npz');rc=p.with_suffix('.json')
                if rc.exists():continue
                trajectory(rn,m,ref,c,arm,p,expected);drop(rc,dict(sha=sha(p),id=k,arm=arm))
        else:raise ValueError(stage)
    (b/'logs'/f'{stage}_{shard}.complete').touch()
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
