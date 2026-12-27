import hashlib,json
from pathlib import Path
import numpy as np
from sim_client import Sim

root=Path('/dev/shm/dec28_corrective')
def digest(arr):return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
def run():
    dest=root/'diagnostics';dest.mkdir(exist_ok=True)
    inputs=sorted((root/'replay_source').glob('*.npz'))
    if len(inputs)!=18:raise ValueError('Incomplete balanced replay inputs')
    sim=Sim(port=22020,server=str(root/'replay_server.py'),log=str(root/'logs/replay_sim.log'))
    try:
        for p in inputs:
            out=dest/(p.stem+'.json')
            if out.exists():continue
            with np.load(p) as r:
                case=(str(r['suite']),int(r['task']),int(r['init']));obs=sim.fresh_reset(*case)
                start=sim.fingerprint()==str(r['start']);cam=hashlib.sha256(obs['img'].tobytes()+obs['state'].tobytes()).hexdigest()==str(r['camera'])
                v=sim.replay_goals(r['applied']);flags=np.asarray(v['flags'],dtype=bool)
                exact=start and cam and str(r['qhash'])==v['q_digest'] and str(r['terminal_hash'])==v['terminal_digest'] and int(r['success'])==bool(v['done'])
                record=dict(source=str(r['source']),case=case,mode=str(r['mode']),verified=exact,reset=start,initial_camera=cam,states=str(r['qhash'])==v['q_digest'],
                    terminal_camera=str(r['terminal_hash'])==v['terminal_digest'],success=int(r['success']),steps=len(flags)-1,
                    goals=v['goals'],goal_objects=v['goal_objects'],final_predicates=flags[-1].tolist(),ever_predicates=flags.any(0).tolist(),objects=v['objects'])
                tmp=out.with_suffix('.part');tmp.write_text(json.dumps(record,indent=2));tmp.replace(out)
    finally:sim.close()
if __name__=='__main__':run()
