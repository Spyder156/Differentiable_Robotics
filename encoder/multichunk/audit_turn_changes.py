"""Post-training test of episode reset and signed turning directions on withheld tasks."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def first_transitions(actions):
    sign = actions[:, -1] > 0
    events = {}
    for t in np.flatnonzero(sign[1:] != sign[:-1]) + 1:
        if t < 5 or t + 6 >= len(sign):
            continue
        if np.all(sign[t-5:t] == sign[t-1]) and np.all(sign[t:t+6] == sign[t]):
            events.setdefault(bool(sign[t]), t)
    return events


def states(model, episode, mask_command=False):
    z, q, a = [torch.as_tensor(episode[k]).float()[None] for k in ('z','q','a')]
    prev = torch.cat([torch.zeros_like(a[:, :1]), a[:, :-1]], dim=1)
    if mask_command:
        prev[..., -1] = 0
    return model.sequence(z, q, prev)[0][0].numpy()


def replay(model, controller, episode):
    z, q, a = [torch.as_tensor(episode[k]).float() for k in ('z','q','a')]
    result = []
    for t in range(min(32, len(a))):
        old = q[t] if controller.previous_q is None else controller.previous_q
        prev = torch.zeros_like(a[t]) if not t else a[t-1]
        h, controller.hidden = model.sequence(z[None,t:t+1], q[None,t:t+1],
            prev.reshape(1,1,-1), old.reshape(1,1,-1), controller.hidden)
        controller.previous_q = q[t]
        result.append(h[0,0].clone())
    return torch.stack(result)


def transfer(groups):
    # Each episode contributes one event of each type. Compare with centroids
    # from other tasks, weighting source tasks and event types equally.
    means = {k: np.mean(v, axis=0) for k,v in groups.items()}
    report = {}
    for col,name in enumerate(('incoming','outgoing','signed_turn','turn_size')):
        per_task = {}
        for held, pairs in groups.items():
            ref = np.mean([v[:,col] for k,v in means.items() if k!=held], axis=0)
            x = np.asarray(pairs)[:,:,col]
            if name=='turn_size':
                score = -np.abs(x[:,:,None,0]-ref[None,None,:,0])
            else:
                score = unit(x) @ unit(ref).T
            margins = np.stack([score[:,0,0]-score[:,0,1],score[:,1,1]-score[:,1,0]])
            per_task[held] = float(np.mean((margins>0)+0.5*(margins==0)))
        report[name] = dict(task_macro_accuracy=float(np.mean(list(per_task.values()))),per_task=per_task)
    return report


@torch.inference_mode()
def audit(root):
    os.environ.setdefault("AKTOK_ROOT", str(root.resolve().parent))
    from multichunk import DestinationController, Mixer
    torch.set_num_threads(1)
    ck=torch.load(root/'models/geometry_s11.pt',map_location='cpu',weights_only=True)
    model=Mixer().eval()
    model.load_state_dict(ck['model'])
    roster=json.loads((root/'cache/manifest.json').read_text())['splits']['unseen']
    conditions={name:defaultdict(list) for name in ("recorded","masked_prior_gripper")}
    resets={}
    controller=DestinationController.__new__(DestinationController)
    for row in roster:
        with np.load(root/'cache/episodes'/row['file']) as ep:
            task=str(row['task'])
            if task not in resets:
                controller.reset(int(task),seed=7)
                first=replay(model,controller,ep)
                controller.reset(int(task),seed=893)
                other=next(r for r in roster if r["task"]!=row["task"])
                with np.load(root/"cache/episodes"/other["file"]) as other_ep:
                    replay(model,controller,other_ep)
                controller.reset(int(task),seed=401)
                second=replay(model,controller,ep)
                resets[task]=float((first-second).abs().max())
            e=first_transitions(ep['a'])
            if len(e)!=2:continue
            for name,groups in conditions.items():
                h=states(model,ep,mask_command=name=="masked_prior_gripper");pair=[]
                for direction in (False,True):
                    # h[t] precedes command t; incoming ends before its first feedback.
                    t=e[direction];u=unit(h[t]-h[t-4]);v=unit(h[t+4]-h[t])
                    dh=v-u
                    pair.append([u,v,unit(dh),np.full_like(dh,np.linalg.norm(dh))])
                groups[task].append(pair)
    groups=conditions["recorded"]
    if len(groups)<2:raise ValueError('Insufficient held-out tasks')
    return dict(checkpoint='models/geometry_s11.pt',roster=len(roster),reset_max_abs=resets,
                eligible_episodes=sum(map(len,groups.values())),episodes_per_task={k:len(v) for k,v in groups.items()},
                gripper_polarity={k:transfer(v) for k,v in conditions.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))
