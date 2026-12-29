"""Preserve the native source timeline and execute exactly one added late retry future."""
import hashlib,json,sys,time,shutil
from pathlib import Path
import numpy as np
from recovery_native import trajectory
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def drop(p,v):
    t=p.with_suffix('.part');t.write_text(json.dumps(v,sort_keys=True));t.replace(p)
def run(root,split,stage,shard,count):
    base=root/split;assert (root/'registered.json').exists()
    meta=json.loads((root/'inputs/recovery/protocol.json').read_text())['tasks'];source={v['key']:v for v in json.loads((root/'inputs/protocol.json').read_text())['sources']}
    cases=[json.loads(v) for v in (base/'cases.jsonl').read_text().splitlines()]
    for row in cases[shard::count]:
        k=row['id'];m=meta[row['task_name']];c=source[row['case']]['targets'][row['target_idx']];d=int(c['decision']);assert row['late_decision']==d
        nrow={x:v for x,v in row.items() if x!='source_close'}
        with np.load(root/'inputs/recovery/refs'/(row['task_name']+'.npz')) as f:ref={x:f[x] for x in f.files}
        mark=base/'receipts'/(k+'_prefix.json')
        while shutil.disk_usage(root).free<12*1024*1024:time.sleep(2)
        if stage=='prefix':
            if mark.exists():continue
            raw=base/'tmp'/(k+'.npz');trajectory(nrow,m,ref,c,'prefix',raw)
            with np.load(raw) as f:
                last=int(f['ticks'][-1]);effective=min(last,d);ix=np.flatnonzero((f['ticks']>effective-20)&(f['ticks']<=effective));assert np.array_equal(f['ticks'][ix],np.arange(effective-19,effective+1))
                out={x:f[x][ix] for x in ('rgb','wrist','q','prev','ticks')};out.update(id=k,instruction=f['instruction'],decision=d)
                assert np.array_equal(out['prev'],ref['action'][out['ticks']-1])
                initial=str(f['initial']);prefix=json.loads(str(f['prefix_hash']));eligible=last>=d
                if eligible:assert str(d) in prefix
            p=base/'prefix'/(k+'.npz');tmp=p.with_suffix('.part')
            with tmp.open('wb') as o:np.savez_compressed(o,**out)
            tmp.replace(p);drop(mark,dict(sensor_sha=sha(p),initial=initial,decision=d,eligible=eligible,last_observed=effective,prefix_hash=prefix,source_action_hash=hashlib.sha256(np.ascontiguousarray(ref['action'][:effective]).tobytes()).hexdigest()));raw.unlink()
        elif stage=='branches':
            p=base/'private'/(k+'_late_retry.npz');receipt=p.with_suffix('.json')
            if receipt.exists():continue
            expected=json.loads(mark.read_text())['prefix_hash'];trajectory(nrow,m,ref,c,'decision',p,expected)
            drop(receipt,dict(id=k,sha256=sha(p),branch='late_retry'))
        else:raise ValueError(stage)
    (base/'logs'/f'{stage}_{shard}.complete').touch()
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
