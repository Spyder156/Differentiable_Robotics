"""Capture identical-prefix physical counterfactuals before visual predictions are compared."""
import argparse,hashlib,json
from itertools import product
from pathlib import Path
import numpy as np
from PIL import Image
from sim_client import Sim


COMMANDS=dict(hold=[0,0,0,0,0,0,-1],close=[0,0,0,0,0,0,1],translate=[.06,0,0,0,0,0,-1])


def resize(arr):
    return np.asarray(Image.fromarray(arr).resize((224,224),Image.Resampling.BICUBIC))


def run(root,server,port):
    root.mkdir(exist_ok=True,parents=True);dest=root/'episodes';dest.mkdir(exist_ok=True)
    plan=dict(suites=['spatial','object','goal','10'],tasks=[0,4],initial=[23,46],commands=COMMANDS,prefix=12,horizon=8,nuisance='True one-pixel reflected image shifts in the four cardinal directions. Native branch receives unchanged pixels and sensors.',goals='Each of the three true unshifted native endpoint images (hold, close, translate). Rank action sequences with frozen source-only world; candidate action histories only. Score selected exact physical branches using achieved jaw width and EE location plus identity. Same history, targets, candidates and compute. Native coordinates and true assignments hidden until choice.',analysis='16 independent start states across 8 fixed tasks; paired intervals by task. Includes all scenes and all beginnings. Same task suite as earlier characterization; initialization IDs new for this physical test.')
    lock=root/'protocol.json'
    if lock.exists():assert json.loads(lock.read_text())==plan
    else:lock.write_text(json.dumps(plan,indent=2))
    sim=Sim(port=port,server=str(server),log=str(root/'simulator.log'))
    try:
        for suite,task,init in product(plan['suites'],plan['tasks'],plan['initial']):
            name=f'fresh_{suite}_{task}_{init}';path=dest/(name+'.npz')
            if path.exists():continue
            ref=None;out={}
            for arm,act in COMMANDS.items():
                obs=sim.fresh_reset(suite,task,init);start=sim.fingerprint();hist=[resize(obs['img'])];q=[obs['state']]
                for _ in range(12):
                    obs=sim.step(COMMANDS['hold']);hist.append(resize(obs['img']));q.append(obs['state'])
                fork=sim.fingerprint();hist=np.stack(hist);q=np.stack(q)
                if ref is None:
                    ref=(start,fork,hist,q)
                    out.update(initial_fingerprint=start,fork_fingerprint=fork,history=hist,history_q=q,prefix_sha256=hashlib.sha256(hist.tobytes()+q.tobytes()).hexdigest())
                if ref[:2]!=(start,fork) or not np.array_equal(ref[2],hist) or not np.array_equal(ref[3],q):raise ValueError(name+' prefix drifted')
                imgs=[];states=[]
                for _ in range(8):
                    obs=sim.step(act);imgs.append(resize(obs['img']));states.append(obs['state'])
                out[arm]=np.stack(imgs);out[arm+'_q']=np.stack(states)
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as f:np.savez_compressed(f,**out)
            tmp.replace(path);print(name,flush=True)
    finally:sim.close()
    (root/'complete.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob('*.npz'))},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('server',type=Path);p.add_argument('--port',type=int,default=17974);a=p.parse_args();run(a.root,a.server,a.port)

