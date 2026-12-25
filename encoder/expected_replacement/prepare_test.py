"""Pack fresh expert windows from episodes absent from both prior target panels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from donor_windows import pack,sha,QUERY


def run(project,root):
    cache=project/'multichunk/cache'
    rows=json.loads((cache/'manifest.json').read_text())['splits']['unseen']
    exclude=set(json.loads((root/'excluded_episodes.json').read_text()))
    lookup={p.stem:p for p in (project/'data/libero_full/data').rglob('*.parquet')}
    texts=json.loads((project/'tasks.json').read_text())
    rng=np.random.default_rng(310721);out=root/'windows';out.mkdir(parents=True,exist_ok=True);panel=[]
    for tid in sorted({r['task'] for r in rows}):
        pool=sorted((r for r in rows if r['task']==tid and r['id'] not in exclude),key=lambda r:r['id'])
        chosen=list(rng.choice(len(pool),min(8,len(pool)),replace=False))
        chosen+=chosen[:8-len(chosen)]
        frames={}
        for idx in chosen:
            row=pool[idx];p=cache/'episodes'/row['file'];vid=pq.read_table(lookup[p.stem],
                    columns=['image','wrist_image','state','actions','episode_index','task_index'])
            with np.load(p) as ep:
                a=ep['a'];q=ep['q'];z=ep['z'];available=sorted(set(np.arange(16,len(a)-15,16))-frames.get(idx,set()));t=int(rng.choice(available));frames.setdefault(idx,set()).add(t)
                assert vid.num_rows==len(a) and vid['episode_index'][0].as_py()==row['id'] and vid['task_index'][0].as_py()==tid
                views=[part for col in ('image','wrist_image') for part in pack([vid[col][t+d].as_py()['bytes'] for d in QUERY])]
                for d in QUERY:
                    np.testing.assert_allclose(q[t+d],vid['state'][t+d].as_py(),atol=1e-6,rtol=0)
                    np.testing.assert_allclose(a[t+d],vid['actions'][t+d].as_py(),atol=1e-6,rtol=0)
                name=f"new_t{tid:02d}_e{row['id']:04d}_f{t:04d}";dst=out/(name+'.npz')
                np.savez_compressed(dst,front=views[0],front_offsets=views[1],wrist=views[2],wrist_offsets=views[3],z=z[t-15:t+16],q=q[t-15:t+16],prev=a[t-16:t+15],action=a[t:t+16],task=texts[str(tid)],task_id=tid,origin=t)
                panel.append(dict(name=name,split='test',task=tid,episode=row['id'],frame=t,sha256=sha(dst)))
    assert len(panel)==80 and len({(r['episode'],r['frame']) for r in panel})==80
    (root/'fresh.json').write_text(json.dumps(panel,sort_keys=True))
    print('Fresh target panel',len(panel),len(exclude),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('project',type=Path);cli.add_argument('root',type=Path);args=cli.parse_args();run(args.project,args.root)

