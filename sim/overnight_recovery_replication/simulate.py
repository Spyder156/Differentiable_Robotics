"""Use the original LIBERO two-branch controller and original sensor observer verbatim."""
import json,os,sys
from pathlib import Path
import numpy as np
from recovery_native import trajectory

def run(base,stage,shard,count):
    protocol=json.loads((base/'protocol.json').read_text());spec=json.loads((base/'inputs/recovery/protocol.json').read_text());source=json.loads((base/'inputs/protocol.json').read_text())
    src={x['key']:x for x in source['sources']};rows=[json.loads(v) for v in (base/'cases.jsonl').read_text().splitlines()]
    assert (base/'registered.json').exists()
    if stage!='prefix':assert (base/'choice_lock.json').is_file()
    if stage=='live':rows=[r for r in rows if r['id'] in protocol['live_rows']]
    for row in rows[shard::count]:
        key=row['id'];meta=spec['tasks'][row['task_name']];cond=src[row['case']]['targets'][row['target_idx']]
        with np.load(base/'inputs/recovery/refs'/(row['task_name']+'.npz')) as f:ref={k:f[k] for k in f.files}
        pre=base/'prefix'/(key+'.npz')
        if stage=='prefix':
            if not pre.exists():trajectory(row,meta,ref,cond,'prefix',pre)
        else:
            with np.load(pre) as f:expected=json.loads(str(f['prefix_hash']))
            choices=('carry','decision') if stage=='branches' else protocol['live_arms']
            for arm in choices:
                path=base/stage/(key+'_'+arm.replace('/','_')+'.npz')
                if path.exists():continue
                reader=None
                if stage=='live':
                    from multiprocessing.connection import Client
                    def reader(payload):
                        fields={k:payload[k] for k in ('rgb','q','prev','ticks','instruction')}
                        with Client(('127.0.0.1',23056),authkey=b'physical-recovery-replication') as conn:
                            conn.send((arm,fields));return conn.recv()
                trajectory(row,meta,ref,cond,'live' if reader else arm,path,expected,reader)
        print(stage,key,flush=True)
    (base/'logs'/f'{stage}_{shard}.complete').touch()
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
