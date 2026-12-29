"""Execute canonical physical control verbatim. Release exactly the 20 predecision sensor frames."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from recovery_native import trajectory

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):
    temp=p.with_suffix('.part');temp.write_text(json.dumps(d,sort_keys=True));temp.replace(p)

def run(base,stage,shard,count):
    spec=json.loads((base/'inputs/recovery/protocol.json').read_text());src={x['key']:x for x in json.loads((base/'inputs/protocol.json').read_text())['sources']}
    rs=[json.loads(v) for v in (base/'cases.jsonl').read_text().splitlines()]
    assert len(rs)==45 and (base/'registered.json').is_file()
    for row in rs[shard::count]:
        key=row['id'];meta=spec['tasks'][row['task_name']];cond=src[row['case']]['targets'][row['target_idx']]
        with np.load(base/'inputs/recovery/refs'/(row['task_name']+'.npz')) as f:ref={k:f[k] for k in f.files}
        mark=base/'receipts'/(key+'_prefix.json')
        if stage=='prefix':
            if mark.exists():continue
            raw=base/'tmp'/(key+'.npz');trajectory(row,meta,ref,cond,'prefix',raw)
            with np.load(raw) as f:
                d=int(f['decision']);idx=np.flatnonzero((f['ticks']>d-20)&(f['ticks']<=d))
                assert np.array_equal(f['ticks'][idx],np.arange(d-19,d+1))
                out={v:f[v][idx] for v in ('rgb','wrist','q','prev','ticks')};out.update(id=key,instruction=f['instruction'],decision=d,initial=f['initial'])
                expected=json.loads(str(f['prefix_hash']));assert str(d) in expected
            p=base/'prefix'/(key+'.npz');tm=p.with_suffix('.part')
            with tm.open('wb') as o:np.savez_compressed(o,**out)
            tm.replace(p);dump(mark,dict(sensor_sha=sha(p),source_raw_sha=sha(raw),prefix_hash=expected,initial=str(out['initial']),decision=d));raw.unlink()
        elif stage=='branches':
            expected=json.loads(mark.read_text())['prefix_hash']
            for arm in ('carry','decision'):
                receipt=base/'private'/f'{key}_{arm}.json'
                if receipt.exists():continue
                p=base/'private'/(key+'_'+arm+'.npz');trajectory(row,meta,ref,cond,arm,p,expected)
                # Only the opaque blob digest is needed to archive. Never inspect outcome fields before lock.
                dump(receipt,{'sha256':sha(p),'id':key,'branch':arm})
        else:raise ValueError(stage)
    (base/'logs'/f'{stage}_{shard}.complete').touch()
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
