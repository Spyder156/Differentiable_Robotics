"""Execute raw or source-scaled ordered motor commands at eight controls per official query."""
from multiprocessing.connection import Client
from collections import deque
import hashlib,json,os
import numpy as np
import torch
from sim_client import Sim
from foundation_data import OUT,PUBLIC,stable,history,fetch
from foundation_fit import Anchor

def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def main():
    torch.set_num_threads(1); dest=OUT/'native';dest.mkdir(exist_ok=True)
    cases=[dict(c,init=idx) for c in json.loads((PUBLIC/'native_protocol.json').read_text())['final']['cases'] if c['init']==18 and c['task'] in (0,4) for idx in (19,43)]
    assert len(cases)==16
    env=Sim(30777,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(PUBLIC/'sim_server.py'),log=str(OUT/'engine.log'))
    con=Client(str(OUT/'motor.sock'),family='AF_UNIX')
    modes={'unchanged':(None,0.)}
    for seed in (11,22,33):
        for arm in ('action','sensory'):
            tag=f'{arm}_{seed}';path=OUT/'fit'/f'{tag}.pt';info=json.loads(path.with_suffix('.json').read_text())
            assert sha(np.frombuffer(path.read_bytes(),dtype='u1'))==info['sha']
            model=Anchor().eval();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            modes[tag]=(model,info['alpha'])
            if seed==11 and arm=='sensory' and info['alpha']!=1:modes['full_sensory_11']=(model,1.)
    try:
        for case in cases:
            for name,(m,coef) in modes.items():
                key=f"{case['suite']}_{case['task']}_{case['init']}";path=dest/f'{key}_{name}.npz'
                if path.exists():continue
                if name!='unchanged' and coef==0:
                    # Explicit output alias with source SHA; no duplicate counted as independent physics.
                    parent=dest/f'{key}_unchanged.npz';assert parent.exists();path.with_suffix('.alias').write_text(parent.name);continue
                obs=env.fresh_reset(case['suite'],case['task'],case['init']);initial=[env.fingerprint(),*[sha(obs[k]) for k in ('img','wrist','state')]]
                tape=deque(maxlen=5);q=deque(maxlen=5);actions=[];base=[];plans=[];frames=[];starts=[]
                horizon=obs['max_steps'];instruction=obs['task']
                for tick in range(horizon+1):
                    tape.append((obs['img'],obs['wrist']));q.append(obs['state'])
                    if tick%8==0 or obs.get('done'):frames.append(np.stack(tape[-1])[:,::5,::5])
                    if obs.get('done') or tick==horizon:break
                    if tick%8==0:
                        p=fetch(con,*tape[-1],q[-1],instruction,stable(('care-released',key,tick)));base.append(p.copy());starts.append(tick)
                        if m is not None:
                            imgs=([tape[0]]*(5-len(tape))+list(tape))[::2];states=([q[0]]*(5-len(q))+list(q))
                            rgb,robot=history(imgs,np.array(states)[[0,3,4]])
                            with torch.no_grad():delta=m(torch.tensor(rgb[None]),torch.tensor(robot[None]),torch.tensor(p[None]))[0][0].numpy()
                            p=p+coef*delta
                        plans.append(p.copy())
                    a=p[tick%8];actions.append(a);obs=env.step(a)
                with path.with_suffix('.part').open('wb') as f:np.savez_compressed(f,initial=initial,success=bool(obs['done']),case=json.dumps(case),actions=actions,base=base,plans=plans,frames=frames,starts=starts,coef=coef)
                path.with_suffix('.part').replace(path)
    finally:
        con.send(None);con.close();env.close()
    (OUT/'native.complete').touch()
if __name__=='__main__':main()
