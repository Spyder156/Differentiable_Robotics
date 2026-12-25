"""Freeze source/demo splits, causal history windows and original camera packets for the official motor."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


QUERY = (0,6,7,8,9,10)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pack(blobs):
    lengths=np.array([len(b) for b in blobs],np.int32)
    return np.frombuffer(b''.join(blobs),np.uint8),np.r_[0,np.cumsum(lengths)]


def prepare(project,out):
    out.mkdir(parents=True,exist_ok=True);windows=out/'windows';windows.mkdir(exist_ok=True)
    cache=project/'multichunk/cache';manifest=json.loads((cache/'manifest.json').read_text())['splits']
    texts=json.loads((project/'tasks.json').read_text())
    paths={p.stem:p for p in (project/'data/libero_full/data').rglob('*.parquet')}
    rng=np.random.default_rng(122526);plan=[]
    for split,subset,per_demo,per_task in [('train','train',2,4),('calibration','validation',1,2),('test','unseen',2,2)]:
        source=manifest[subset]
        for task in sorted({r['task'] for r in source}):
            items=sorted((r for r in source if r['task']==task),key=lambda r:r['id'])
            take=rng.choice(len(items),min(per_task,len(items)),replace=False)
            for idx in take:
                r=items[idx];path=cache/'episodes'/r['file']
                with np.load(path) as ep:
                    count=len(ep['a'])
                    # All source/native clocks are aligned to 16-tick blocks.
                    eligible=np.arange(16,count-16+1,16)
                    if len(eligible)<per_demo:raise ValueError(f'Short episode {path}')
                    times=np.sort(rng.choice(eligible,per_demo,replace=False))
                    video=pq.read_table(paths[path.stem],columns=['image','wrist_image','state','actions','episode_index','task_index'])
                    if video.num_rows!=count or video['episode_index'][0].as_py()!=r['id'] or video['task_index'][0].as_py()!=task:
                        raise ValueError('Converted trajectory differs from source episode')
                    for origin in times:
                        origin=int(origin);name=f"{split}_t{task:02d}_e{r['id']:04d}_f{origin:04d}"
                        f=windows/(name+'.npz')
                        obs=[]
                        for key in ('image','wrist_image'):
                            obs.extend(pack([video[key][origin+d].as_py()['bytes'] for d in QUERY]))
                        q=ep['q'][origin-15:origin+16].astype(np.float32)
                        acts=ep['a'][origin:origin+16].astype(np.float32)
                        for d in QUERY:
                            if not np.allclose(video['state'][origin+d].as_py(),q[15+d],rtol=0,atol=1e-6):
                                raise ValueError('Original exposure and cached robot state disagree')
                            if not np.allclose(video['actions'][origin+d].as_py(),acts[d],rtol=0,atol=1e-6):
                                raise ValueError('Native motor commands do not line up')
                        if not f.exists():
                            np.savez_compressed(f,front=obs[0],front_offsets=obs[1],wrist=obs[2],wrist_offsets=obs[3],
                                      z=ep['z'][origin-15:origin+16],q=q,prev=ep['a'][origin-16:origin+15],
                                      action=acts,task=texts[str(task)],task_id=task,origin=origin)
                        plan.append(dict(name=name,split=split,task=task,episode=r['id'],frame=origin,sha256=sha(f)))
    norm=np.load(project/'tokenizer5/tok7_lang_fixed10/norm.npz')['a_std'].tolist()
    receipt=dict(windows=plan,query_offsets=QUERY,source_action_std=norm,
         native_panel=[{'suite':'10','task':i,'init':start} for start in (14,41) for i in range(10)],
         modes=['geometry','free','fixed8'],motor='Physical-Intelligence/openpi pi05_libero',
         noise='Same first plan noise and same second plan noise in every candidate on one window.',
         runtime='Exactly two genuine plans per complete 16 controls. First duration 6..10, second 16-first.',
         training='Three seeds, exact differentiable expected sum of the two frozen motor command errors. No target-task costs in tuning.')
    outpath=out/'protocol.json';encoded=json.dumps(receipt,sort_keys=True)
    if outpath.exists() and outpath.read_text()!=encoded:raise ValueError('Scientific protocol changed')
    outpath.write_text(encoded)
    print({s:sum(r['split']==s for r in plan) for s in ('train','calibration','test')},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('project',type=Path);cli.add_argument('out',type=Path)
    a=cli.parse_args();prepare(a.project,a.out)
