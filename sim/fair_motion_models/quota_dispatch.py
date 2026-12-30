"""Verify the input roster and frozen clocks before any running-budget cross evaluation."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from angle_dispatch import seal, sha
from contact_dispatch import send
from mirror import BASE,REMOTE,write
from optional import optional_lane

S=Path(__file__).parent;D=BASE/'demonstrations';OUT=D/'quota_cross';REMOTE_DIR='/tmp/fair_motion_models'


def receive(job):
    hdr=json.loads(job.stdout.readline());assert hdr['name']=='result.json' and hdr['length']<8_000_000
    blob=job.stdout.read(hdr['length']);digest=hashlib.sha256(blob).hexdigest();assert digest==hdr['sha'];job.stdin.write((digest+'\n').encode());job.stdin.flush();return blob


def summary(sets):
    out={}
    for split in ('validation','unseen'):
        rows=[[r for r in v['rows'] if r['split']==split] for v in sets];tasks=sorted({r['task']for r in rows[0]});arms=tuple(rows[0][0]['results']);stats={};diff={};overlap={};n=len(rows[0]);rng=np.random.default_rng(7260);boot=rng.integers(len(tasks),size=(6000,len(tasks)))
        for arm in arms:
            items=[r['results'][arm]for sample in rows for r in sample];per_task={k:[np.mean([r['results'][arm][k]for sample in rows for r in sample if r['task']==t])for t in tasks]for k in ('arm','jaw','combined')}
            stats[arm]=dict(task_mean={k:float(np.mean(v))for k,v in per_task.items()},task_values=per_task,calls_by_seed=[sum(r['results'][arm]['calls']for r in sample)for sample in rows],controls=sum(r['ticks']for r in rows[0]),sampled_windows=n,seed_executions=len(items))
        for source in ('recipient','transplant'):
            for motor in ('direct','turn'):
                a=f'{source}/turn/{motor}';b=f'{source}/direct/{motor}';key=f'{source}/turn_minus_direct/{motor}';vals={}
                for metric in ('arm','jaw','combined'):
                    d=np.array(stats[a]['task_values'][metric])-stats[b]['task_values'][metric];vals[metric]=dict(mean=float(d.mean()),interval=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),per_task=d.tolist())
                equal=[r for sample in rows for r in sample if r['results'][a]['calls']==r['results'][b]['calls']];n_eligible=len(equal);t_eligible=sorted({r['task']for r in equal});delta=[float(np.mean([r['results'][a]['arm']-r['results'][b]['arm']for r in equal if r['task']==t]))for t in t_eligible]
                vals['descriptive_equal_count_episodes']=dict(seed_executions=n_eligible,total=n*len(rows),tasks=len(t_eligible),arm_task_mean_delta=float(np.mean(delta))if delta else None)
                diff[key]=vals
                overlap[key]=int(max(abs(r['results'][a]['calls']-r['results'][b]['calls'])for sample in rows for r in sample))
        out[split]=dict(tasks=tasks,episodes=n,arms=stats,paired=diff,largest_per_episode_call_difference=overlap)
    return out


def main():
    OUT.mkdir(exist_ok=True,parents=True);write(OUT/'protocol.json',(S/'quota_protocol.json').read_bytes());src=S/'quota_remote.py';subprocess.run(REMOTE+[f'cat > {REMOTE_DIR}/quota_remote.py'],input=src.read_bytes(),check=True)
    cases=json.loads((D/'roster.json').read_text())['cases'];ck={s:{k:BASE/'models'/f'{k}_{s}_9600.pt'for k in ('direct','turn')}for s in (11,22,33)}
    seal(OUT/'input_lock.json',dict(protocol=sha(OUT/'protocol.json'),original_demo_complete=sha(D/'compact_complete.json'),roster=sha(D/'roster.json'),weights={s:{k:sha(p)for k,p in v.items()}for s,v in ck.items()},source={n:sha(S/n)for n in ('quota_remote.py','quota_dispatch.py','demo_metrics.py','demo_remote.py','model.py')}))
    for s,paths in ck.items():
        dest=OUT/f'seed_{s}.json'
        if dest.exists():continue
        natural={}
        for k in paths:
            report=json.loads((D/f'{k}_{s}_9600.json').read_text());natural[k]={str(r['episode']):r['starts']for r in report['rows']}
        cfg=dict(seed=s,cases=cases,natural=natural,weights={k:sha(p)for k,p in paths.items()})
        with optional_lane(),(OUT/'run.log').open('ab',buffering=0)as log,subprocess.Popen(REMOTE+[f'cd {REMOTE_DIR} && OMP_NUM_THREADS=1 python -u quota_remote.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as job:
            send(job,json.dumps(cfg).encode());
            for k in ('direct','turn'):send(job,paths[k].read_bytes())
            data=receive(job);assert job.wait()==0;write(dest,data)
    files=[OUT/f'seed_{s}.json'for s in ck];seal(OUT/'summary.json',dict(input_lock=sha(OUT/'input_lock.json'),result_sha={p.name:sha(p)for p in files},results=summary([json.loads(p.read_text())for p in files])))


if __name__=='__main__':main()
