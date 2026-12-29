"""Run the four registered actors with fresh physics and record all applied controls."""
import argparse,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
import torch
from design import cases,CONDITIONS,SEEDS,sha,write
from native import Camera,observe_trial,parity
from native_joint import store
from native_time import TimedControl
from paths import PhysicalActor

@torch.inference_mode()
def main(root,width,port):
    sys.path.insert(0,str(root/'inputs'))
    from sim_client import Sim
    torch.set_num_threads(2)
    parity(root)
    camera=Camera(root/'inputs',Path(os.environ['INERTIA_V1C']))
    tasks=json.loads((root/'inputs/tasks.json').read_text())
    pool=ThreadPoolExecutor(width)
    sims=list(pool.map(lambda i:Sim(port=port+i,server=str(root/'inputs/server.py'),log=str(root/'logs'/f'physics{i}.log')),range(width)))
    try:
        for seed in SEEDS:
            for fold in range(2):
                folder=root/f'fold{fold}'
                for mode,rule in CONDITIONS:
                    tag=f'{mode}_{rule}_{seed}';fitted=f'{mode}_{seed}'
                    weight=folder/'models'/(fitted+'.pt');receipt=folder/'locks'/(fitted+'.json')
                    while not receipt.exists():time.sleep(3)
                    lock=json.loads(receipt.read_text())
                    assert sha(weight)==lock['weight'] and sha(folder/'protocol.json')==lock['protocol']
                    model=PhysicalActor(mode).cuda().eval();ck=torch.load(weight,map_location='cpu',weights_only=True);model.load_state_dict(ck['state'])
                    dest=folder/'native'/tag;dest.mkdir(exist_ok=True,parents=True)
                    roster=[(c,dest/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}.npz") for c in cases(fold)]
                    todo=[(c,p) for c,p in roster if not p.exists()]
                    for i in range(0,len(todo),width):
                        batch=todo[i:i+width];sessions={}
                        obs=list(pool.map(lambda item:item[0].fresh_reset(item[1]['suite'],item[1]['task'],item[1]['init']),zip(sims,[b[0] for b in batch])))
                        for j,((case,_),o) in enumerate(zip(batch,obs)):
                            k=case['task_index_expected'];assert camera.clean(tasks[str(k)])==camera.clean(o['task']),(k,o['task'])
                            ctor=partial(TimedControl,case=case,rule=rule,source_duration=ck['selected']['duration_weights'])
                            sessions[j]=observe_trial(sims[j],camera,model,root,tag,case,o,sha(receipt),controller=ctor,weight_hash=lock['weight'])
                        imgs={j:next(s) for j,s in sessions.items()}
                        while imgs:
                            ids=list(imgs);z=camera.encode([imgs[j] for j in ids]);cmd=[sessions[j].send(v) for j,v in zip(ids,z)]
                            obs=list(pool.map(lambda item:sims[item[0]].step(item[1]),zip(ids,cmd)))
                            for j,o in zip(ids,obs):
                                try:imgs[j]=sessions[j].send(o)
                                except StopIteration as stop:
                                    row=stop.value;row.pop('z');row.pop('memory');row['fold']=fold;row['fitseed']=seed;row['mode']=mode;row['rule']=rule
                                    t=np.arange(row['steps']);cut=np.asarray(row['launch']);which=np.searchsorted(cut,t,side='right')-1
                                    assert np.array_equal(row['a'],np.asarray(row['proposal'])[which,t-cut[which]])
                                    assert all(np.sum((cut>=n)&(cut<n+12))==2 for n in range(0,len(t)-11,12))
                                    store(batch[j][1],row);del imgs[j]
                        print('native',fold,tag,i+len(batch),'/',len(todo),flush=True)
                    write(dest/'complete.json',{'trial_digests':{p.name:sha(p) for _,p in roster},'weight':sha(weight),'lock':sha(receipt)},True)
        (root/'native.complete').write_text('Both complete held-out seeds and source controls.\n')
    finally:list(pool.map(lambda v:v.close(),sims));pool.shutdown()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--width',type=int,default=8);p.add_argument('--port',type=int,default=26500);x=p.parse_args();main(x.root,x.width,x.port)
