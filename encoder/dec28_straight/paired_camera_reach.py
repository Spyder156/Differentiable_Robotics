"""Isolate the incremental straightening loss on the measured planar reaching panel."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


METHODS=('prediction','straight')
SEEDS=(11,22,33)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def register(root):
    original=root/'confirm_reach'
    out=root/'paired_camera';out.mkdir(exist_ok=True)
    plan=json.loads((original/'protocol.json').read_text())
    cases=sorted(plan['cases'],key=lambda c:sha256(f"paired-guard-436/{c['key']}".encode()).digest())
    cases=[{**case,'seed':SEEDS[i%3]} for i,case in enumerate(cases)]
    assert len(cases)==78 and set(Counter(c['seed'] for c in cases).values())=={26}
    weights=root/'guarded/models'
    protocol=dict(primary='Mean final physical hand error, new straightened minus matched prediction-only camera, equal weight to 78 task IDs. Paired 95% task bootstrap with 20000 draws, seed 234712. Report both 10 mm hits and per-fit directions. No selection between fit seeds.',
        design='Use all 156 existing original-camera confirmation goals. The existing INERTIA and DINO outcomes on this panel were already known when this extension was specified. The two new camera controllers have never been run here. Their three source-trained pairs are fixed. Hash assign one pair per task, 26 tasks per seed. Reproduce all original reset, goal-generation and reference action traces. Include a same-runtime DINO control in every native trial and check it exactly against the previous DINO rollout.',
        camera='Small 17 × 32 spatial encoders consume full-precision DINO projected into 17 × 32 half-stored source-whitened cells. Fit uses strong appearance and covariance guards. The only experimental difference inside a seed is the 0 vs 0.35 straightening coefficient. Each local inverse is built by separately encoding the same 240 source starts and five cardinal/hold endpoints. Freeze both motor algorithm and K=16, with no new calibration rewards or labels.',
        original_protocol=sha(original/'protocol.json'),original_results=sha(original/'results.json'),
        training_protocol=sha(root/'guarded/protocol.json'),motor_bank=sha(root/'closed_reach/bank.npz'),
        camera_runtime=plan['camera_runtime'],commands_xy=plan['commands_xy'],cases=cases,
        weights={f'small_{m}_{s}.pt':sha(weights/f'small_{m}_{s}.pt') for s in SEEDS for m in METHODS})
    file=out/'protocol.json';data=json.dumps(protocol,indent=1)
    if file.exists() and file.read_text()!=data:raise ValueError('Changed protocol')
    file.write_text(data);(out/'scenes').mkdir(exist_ok=True)


def transformed_controllers(folder,plan,xy):
    import torch
    from closed_reach import Servo
    from straight_model import VisualEncoder
    worlds={};encoders={}
    with np.load(folder/'bank.npz') as bank:
        x=bank['dino_starts']
        effects=bank['dino_effects'];raw=Servo(x,effects,xy)
    def encode(net,arr):
        with torch.inference_mode():
            tensor=torch.as_tensor(arr.reshape(-1,17,32),dtype=torch.float32)
            return net(tensor).reshape(*arr.shape).numpy()
    for seed in SEEDS:
        for method in METHODS:
            name=f'small_{method}_{seed}.pt';path=folder/name
            assert sha(path)==plan['weights'][name]
            ck=torch.load(path,map_location='cpu',weights_only=True)
            assert ck['seed']==seed and ck['straightness_weight']==(0 if method=='prediction' else .35)
            net=VisualEncoder(False).eval();net.load_state_dict(ck['encoder'])
            start=encode(net,x);end=encode(net,x[:,None]+effects)
            worlds[seed,method]=Servo(start,end-start[:,None],xy)
            encoders[seed,method]=net
    return raw,worlds,encoders,encode


def register_cross(root):
    parent=root/'paired_camera'
    original=json.loads((parent/'protocol.json').read_text())
    out=parent/'cross';out.mkdir(exist_ok=True);(out/'scenes').mkdir(exist_ok=True)
    original['allocation']='Complete the remaining two paired fit seeds on every one of the 156 requested images. The initial balanced fit assignment remains a separate prospective analysis. The full factorial analysis first averages all three differences per goal, then both goals per task, then the 78 tasks. Show each seed separately on all 78 identical tasks. Commit the extension before inspecting the new encoder results; the only pilot check was baseline DINO parity.'
    original['balanced_protocol']=sha(parent/'protocol.json')
    p=out/'protocol.json';data=json.dumps(original,indent=1)
    if p.exists() and p.read_text()!=data:raise ValueError('Changed complete-fit protocol')
    p.write_text(data)


def acquire(folder,episodes,port,skip,cross=False):
    import torch
    from closed_reach import Camera,packet,rez
    from sim_client import Sim
    torch.set_num_threads(1)
    plan=json.loads((folder/'protocol.json').read_text());assert sha(folder/'bank.npz')==plan['motor_bank']
    xy=np.array(plan['commands_xy']);actions=np.zeros((len(xy),7),np.float32);actions[:,:2]=xy;actions[:,-1]=-1
    raw,worlds,nets,encode=transformed_controllers(folder,plan,xy)
    camera=Camera(folder/'offgrid_stream.py',folder/'camera.log')
    assert camera.meta==plan['camera_runtime']
    sim=Sim(port=port,server='/dev/shm/dec28_straight/code/sim_server.py',log=str(folder/'sim.log'))
    def reset(case,prefix):
        obs=sim.fresh_reset('90',case['task'],case['init']);initial=sim.fingerprint()
        for control in prefix:obs=sim.step(control)
        return (initial,sim.fingerprint()),obs
    def execute(policy,first):
        states=[];images=[];sequence=[];obs=first
        for step in range(4):
            idx=policy(step,obs);sequence.append(idx)
            for _ in range(8):obs=sim.step(actions[idx]);states.append(obs['state'].copy())
            images.append(rez(obs['img']))
        return np.array(states),np.array(images),np.array(sequence)
    try:
        for case in plan['cases']:
            seed=case['seed']
            with np.load(episodes/case['donor']) as f:prefix=list(f['a'][:case['history_ticks']])+[actions[0]]*4
            for goal,reference in enumerate(case['goals']):
                key=f"{case['key']}_g{goal}"
                if key in skip:continue
                fork,first=reset(case,prefix);q0=first['state'].copy();rgb0=rez(first['img'])
                ref,imgs,_=execute(lambda t,obs:reference[t],first);cache={}
                def features(img):
                    k=img.tobytes()
                    if k not in cache:cache[k]=camera(img)['dino']
                    return cache[k]
                goal_z=features(imgs[-1]);states=[];frames=[];commands=[]
                allocation=[(s,m) for s in SEEDS if s!=seed for m in METHODS] if cross else [(seed,m) for m in METHODS]
                allocation += [(seed,'dino'),(seed,'replay')]
                arm_names=[f'{m}_{s}' if cross and m in METHODS else m for s,m in allocation]
                for fit_seed,arm in allocation:
                    actual,start=reset(case,prefix)
                    assert actual==fork and np.array_equal(q0,start['state']) and np.array_equal(rgb0,rez(start['img']))
                    objective=encode(nets[fit_seed,arm],goal_z) if arm in METHODS else goal_z
                    def choose(t,obs):
                        if arm=='replay':return reference[t]
                        z=features(rez(obs['img']))
                        if arm=='dino':return raw.feedback(z,objective)
                        return worlds[fit_seed,arm].feedback(encode(nets[fit_seed,arm],z),objective)
                    q,rgb,seq=execute(choose,start)
                    if arm=='replay':assert np.array_equal(q,ref) and np.array_equal(imgs,rgb)
                    states.append(q);frames.append(rgb);commands.append(seq)
                packet(key,dict(q=states,rgb=frames,choices=commands,reference_q=ref,rgb_start=rgb0,rgb_goal=imgs[-1],
                    fork=fork,seed=seed,arms=arm_names,q_start=q0))
    finally:sim.close();camera.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','capture','receive']);p.add_argument('root',type=Path)
    p.add_argument('--port',type=int,default=22177);p.add_argument('--episodes',type=Path,default=Path('/dev/shm/dec27_repr/episodes'))
    p.add_argument('--skip',default='');p.add_argument('--cross',action='store_true');a=p.parse_args()
    if a.mode=='register':
        if a.cross:register_cross(a.root)
        else:register(a.root)
    elif a.mode=='capture':acquire(a.root,a.episodes,a.port,set(a.skip.split(',')),a.cross)
    else:
        from counterfactual_capture import receive
        receive(a.root)
