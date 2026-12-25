"""Re-query the released motor on separately rendered states immediately before divergence."""
import argparse
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np


def replay(root,conn):
    spec=json.loads((root/'inputs.json').read_text())
    key=f'fclock/{spec["task"]}/{spec["init"]}/{spec["ordinal"]}'
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')
    with np.load(root/'references.npz') as z:small=z['small'];large=z['large']
    results=[]
    for p in sorted(root.glob('query*.npz')):
        with np.load(p) as a:
            message={k:a[k] for k in ('img','wrist','state')}
            conn.send(dict(**message,task=str(a['task']),seed=seed));motor=conn.recv()
            results.append(dict(sample=p.name,wrist=hashlib.sha256(message['wrist'].tobytes()).hexdigest(),
                external=hashlib.sha256(message['img'].tobytes()).hexdigest(),state=hashlib.sha256(message['state'].tobytes()).hexdigest(),
                small_match=bool(np.array_equal(motor,small)),large_match=bool(np.array_equal(motor,large)),
                max_diff_small=float(np.max(abs(motor-small))),max_diff_large=float(np.max(abs(motor-large)))))
    (root/'model_replay.json').write_text(json.dumps(dict(**spec,draw_seed=seed,results=results),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('socket')
    a=p.parse_args()
    with Client(a.socket,family='AF_UNIX') as conn:
        replay(a.root,conn)
        conn.send(None)
