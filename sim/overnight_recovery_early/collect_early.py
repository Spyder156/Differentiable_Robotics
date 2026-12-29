"""Run unchanged reference commands until six ticks before source closure and branch genuine futures."""
import json,sys,hashlib,shutil,time
from pathlib import Path
import numpy as np
from early_native import trajectory
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def drop(p,v):
    t=p.with_suffix('.part');t.write_text(json.dumps(v,sort_keys=True));t.replace(p)
def run(root,split,stage,shard,count):
    assert (root/'registered.json').exists()
    rows=[json.loads(v) for v in (root/split/'cases.jsonl').read_text().splitlines()]
    meta=json.loads((root/'inputs/recovery/protocol.json').read_text())['tasks'];sources={v['key']:v for v in json.loads((root/'inputs/protocol.json').read_text())['sources']};base=root/split
    for row in rows[shard::count]:
        key=row['id'];m=meta[row['task_name']];c=dict(sources[row['case']]['targets'][row['target_idx']]);d=c['close']-6;c['decision']=d;assert d==row['early_decision']
        with np.load(root/'inputs/recovery/refs'/(row['task_name']+'.npz')) as f:ref={k:f[k] for k in f.files}
        native_row={k:v for k,v in row.items() if k!='source_close'}
        receipt=base/'receipts'/(key+'_prefix.json')
        while shutil.disk_usage(root).free<12*1024*1024:time.sleep(2)
        if stage=='prefix':
            if receipt.exists():continue
            raw=base/'tmp'/(key+'.npz');trajectory(native_row,m,ref,c,'prefix',raw)
            with np.load(raw) as f:
                ix=np.flatnonzero((f['ticks']>d-20)&(f['ticks']<=d));assert np.array_equal(f['ticks'][ix],np.arange(d-19,d+1))
                out={k:f[k][ix] for k in ('rgb','wrist','q','prev','ticks')};out.update(instruction=f['instruction'],id=key,decision=d)
                initial=str(f['initial']);expected=json.loads(str(f['prefix_hash']));assert str(d) in expected
                assert np.array_equal(out['prev'],ref['action'][out['ticks']-1])
            p=base/'prefix'/(key+'.npz');t=p.with_suffix('.part')
            with t.open('wb') as o:np.savez_compressed(o,**out)
            t.replace(p);drop(receipt,dict(sensor_sha=sha(p),prefix_hash=expected,initial=initial,decision=d,source_action_hash=hashlib.sha256(np.ascontiguousarray(ref['action'][:d]).tobytes()).hexdigest()));raw.unlink()
        elif stage=='branches':
            expected=json.loads(receipt.read_text())['prefix_hash']
            for arm in ('carry','decision'):
                p=base/'private'/f'{key}_{arm}.npz';audit=p.with_suffix('.json')
                if audit.exists():continue
                trajectory(native_row,m,ref,c,arm,p,expected);drop(audit,dict(sha256=sha(p),id=key,branch=arm))
        else:raise ValueError(stage)
    (base/'logs'/f'{stage}_{shard}.complete').touch()
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
