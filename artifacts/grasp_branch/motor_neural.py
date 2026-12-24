"""Keep the validation-tied neural actor as a separately frozen continuous execution ablation."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json

import numpy as np
from evaluate import cluster_interval,digest,write_json
from motor_study import MOTOR,ROOT,forks,launch,restore_jobs


def main():
    lock=MOTOR/'motor_lock.json';primary=json.loads(lock.read_text())
    if primary['validation_successes']['neural']!=primary['validation_successes']['affine']:
        raise ValueError('This analysis is restricted to a native validation tie')
    neural=MOTOR/'models/neural.npz';out=MOTOR/'fresh/neural'
    secondary=MOTOR/'fresh/neural_lock.json'
    if secondary.exists():raise ValueError('Secondary study already sealed')
    write_json(secondary,dict(utc=datetime.now(timezone.utc).isoformat(),weights=digest(neural),
        inputs=digest(MOTOR/'fresh/targets.json'),primary_lock=digest(lock),episodes=48,decisions=primary['cohorts']['fresh']))
    jobs=restore_jobs('test','fresh-neural',3,out,MOTOR/'fresh/targets.json',neural,True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(launch,jobs))
    groups=primary['cohorts']['fresh'];ids=groups['ids'];scene=np.array([i[:4] for i in ids])
    records=forks(out,48)
    scripted=MOTOR/'fresh/scripted';affine=MOTOR/'fresh/learned'
    import time
    while len(list(scripted.glob('*.json')))<48 or len(list(affine.glob('*.json')))<48:time.sleep(3)
    tables={name:forks(folder,48) for name,folder in [('neural',out),('affine',affine),('scripted',scripted)]}
    for key,row in records.items():
        for t in tables.values():
            if t[key]['verified_fork']!=row['verified_fork']:raise ValueError(f'Fork changed for {key}')
    report={}
    for name,choices in groups['policies'].items():
        vals={}
        for actor,table in tables.items():
            ys=[]
            for trial,choice in zip(ids,choices):
                core,color=trial.rsplit('_',1);t=int(color=='red')
                ys.append(int(table[core]['success'][t+1 if choice else 0][t]))
            vals[actor]=np.array(ys)
        report[name]=dict(calls=sum(choices),successes={k:int(v.sum()) for k,v in vals.items()},
                 neural_minus_affine=cluster_interval(vals['neural']-vals['affine'],scene),
                 neural_minus_scripted=cluster_interval(vals['neural']-vals['scripted'],scene))
    write_json(MOTOR/'fresh/neural_outcomes.json',dict(lock_sha256=digest(secondary),results=report))


if __name__=='__main__':
    main()
