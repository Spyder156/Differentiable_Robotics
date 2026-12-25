"""Rehearse all five native pixel-clock paths on actually executed π0.5 controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from native_anchor import AnchorAssets
from pixel_clock_model import Scheduler, load_heads
from sim_client import Sim


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('study',type=Path);p.add_argument('original',type=Path)
    p.add_argument('--server',required=True);p.add_argument('--port',type=int,default=17972)
    a=p.parse_args()
    modes=json.loads((a.study/'protocol.json').read_text())['modes']
    bank=load_heads(a.study)
    sim=Sim(port=a.port,server=a.server,log=str(a.study/'logs/rehearsal_sim.log'))
    try:
        obs=sim.fresh_reset('10',0,14)
        assets=AnchorAssets();state=assets.state(assets.task_id(obs['task']))
        clocks={m:Scheduler(m,bank.get(m,[])) for m in modes};cuts={m:[] for m in modes}
        scores={m:[] for m in modes}
        with np.load(a.original) as d:
            fingerprint=sim.fingerprint()
            camera=sha256(obs['img'].tobytes()+obs['wrist'].tobytes()+obs['state'].tobytes()).hexdigest()
            reference_physics=str(d['sim_digest']);reference_cameras=str(d['camera_digest'])
            prev=np.zeros(7,np.float32)
            qeq=[];cameraeq=[]
            for t in range(32):
                qeq.append(np.array_equal(obs['state'],d['q'][t]))
                idx=np.flatnonzero(d['frame_times']==t)
                if len(idx):cameraeq.append(all(np.array_equal(obs[k][::2,::2],d[col][idx[0]]) for k,col in [('img','rgb'),('wrist','wrist')]))
                z=state.observe(assets.vision_batch([obs['img']])[0])
                for m,c in clocks.items():
                    c.observe_image(obs['img'])
                    cut,v=c.tick(t,z,obs['state'],prev)
                    if cut:cuts[m].append(t)
                    if np.isfinite(v):scores[m].append(float(v))
                prev=d['action'][t];obs.update(sim.step(prev))
        for m,ticks in cuts.items():
            if len(ticks)!=4 or ticks[0]!=0 or ticks[2]!=16 or not (6<=ticks[1]<=10 and 22<=ticks[3]<=26):
                raise ValueError(f'Bad native quota {m}: {ticks}')
            if m!='fixed8' and not scores[m]:raise ValueError('No measured native score for '+m)
        if cuts['fixed8']!=[0,8,16,24] or not all(qeq) or not all(cameraeq) or reference_cameras!=camera:
            raise ValueError('Original camera-state stream changed on native rehearsal')
        out=dict(stage='Execution rehearsal on recorded controls only. Common hardware parity is separately required on the efficacy host.',
                 applied_controls=32,identical_all_q=all(qeq),identical_saved_cameras=all(cameraeq),
                 canonical_first_observation=camera==reference_cameras,canonical_sim_fingerprint=fingerprint==reference_physics,
                 cuts=cuts,finite_scores={m:len(s) for m,s in scores.items()})
        (a.study/'rehearsal.json').write_text(json.dumps(out,indent=2))
        print(json.dumps(out))
    finally:
        sim.close()


if __name__=='__main__':main()
