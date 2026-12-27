"""Independent LIBERO-90 confirmation using the unchanged camera and original Servo."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from closed_reach import Camera,Servo,packet
from counterfactual_capture import receive,rez


def hash_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def acquire(args):
    from sim_client import Sim
    plan=json.loads((args.root/'protocol.json').read_text());xy=np.array(plan['commands_xy']);controls=np.zeros((len(xy),7),dtype='float32');controls[:,:2]=xy;controls[:,-1]=-1
    with np.load(args.root/'bank.npz') as f:
        worlds={k:Servo(f[k+'_starts'],f[k+'_effects'],xy) for k in ('inertia','dino')}
    camera=Camera(args.root/'offgrid_stream.py',args.root/'confirm_camera.log')
    assert camera.meta==plan['camera_runtime']
    sim=Sim(port=22144,server='/dev/shm/dec28_straight/code/sim_server.py',log=str(args.root/'confirm_simulator.log'))
    skip=set(args.skip.split(','))
    def reset(c,prefix):
        first=sim.fresh_reset('90',c['task'],c['init']);a=sim.fingerprint()
        for u in prefix:obs=sim.step(u)
        return a,sim.fingerprint(),rez(obs['img']),obs['state'].copy(),first['task']
    def run(policy,obs0):
        current=obs0;states=[];photos=[];actions=[]
        for t in range(4):
            a=policy(t,current);actions.append(a)
            for _ in range(8):
                obs=sim.step(controls[a]);states.append(obs['state'].copy())
            current=rez(obs['img']);photos.append(current)
        return np.stack(states),np.stack(photos),np.array(actions)
    try:
        for c in plan['cases']:
            active=[g for g in range(2) if c['key']+f'_g{g}' not in skip]
            if not active:continue
            with np.load(args.episodes/c['donor']) as f:prefix=list(f['a'][:c['history_ticks']])+[controls[0]]*4
            for g in active:
                name=c['key']+f'_g{g}';reference=c['goals'][g];start=reset(c,prefix)
                ref,ref_photos,_=run(lambda t,image:reference[t],start[2]);goal=camera(ref_photos[-1]);origin=camera(start[2])
                states=[];images=[];choices=[];fingerprints=[];frame_hashes=[]
                for arm in plan['arms']:
                    a,b,img,q,lang=reset(c,prefix)
                    if (a,b)!=start[:2] or not np.array_equal(q,start[3]) or not np.array_equal(img,start[2]) or lang!=start[4]:
                        raise RuntimeError('Native origin mismatch on '+name)
                    def select(t,image):
                        if arm=='replay':return reference[t]
                        current=origin[arm] if t==0 else camera(image)[arm]
                        return worlds[arm].feedback(current,goal[arm])
                    out,frames,us=run(select,img)
                    if arm=='replay' and (not np.array_equal(ref,out) or not np.array_equal(ref_photos,frames)):
                        raise RuntimeError('Native reference replay mismatch on '+name)
                    states.append(out);images.append(frames);choices.append(us);fingerprints.append([a,b]);frame_hashes.append(hash_array(img))
                packet(name,dict(q=np.stack(states),rgb=np.stack(images),choices=np.stack(choices),reference_q=ref,reference_images=ref_photos,reference_cmd=reference,
                    q_start=start[3],rgb_start=start[2],rgb_target=ref_photos[-1],initial=start[0],fork=start[1],fingerprints=fingerprints,
                    origin_frame_sha=frame_hashes,goal_frame_sha=hash_array(ref_photos[-1]),instruction=start[4],arms=plan['arms'],camera=json.dumps(camera.meta,sort_keys=True)))
    finally:sim.close();camera.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['capture','receive']);p.add_argument('root',type=Path)
    p.add_argument('--episodes',type=Path,default=Path('/dev/shm/dec27_repr/episodes'));p.add_argument('--skip',default='');a=p.parse_args()
    if a.mode=='capture':acquire(a)
    else:receive(a.root)

