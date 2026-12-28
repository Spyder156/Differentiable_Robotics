"""Cross goal language at the motor and timing readouts inside identical physical starts."""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from design import PAIRS, register, sha
from joint import CANDIDATES, JointActor
from native import Camera, Controller, array_hash
from native_joint import store, uniform
from sim_client import Sim


class Crossed(Controller):
    def __init__(self, actor, language, alternative, case, rule):
        super().__init__(actor, language)
        self.other = alternative.reshape(1, -1)
        self.case = dict(suite="crossed_goal", task=case["origin"], init=case["init"])
        self.rule = rule
        self.trace = {k:[] for k in ("candidate", "p", "bend", "signed_cosine", "other_plan_l1", "u", "launch", "proposal")}

    @torch.inference_mode()
    def command(self, z, q, t):
        self.hist.append((z.copy(), q.copy(), self.previous.copy(), t))
        phase = t % 12
        launch = phase == 0
        if launch:
            self.used = False
        read = phase in CANDIDATES and not self.used
        if launch or read:
            inputs = self.batch()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                memory, path = self.actor.observe(*inputs)
                if read:
                    alt_mem, alt_path = self.actor.observe(*inputs[:-1], self.other)
                    logits, bend = self.actor.hazard(memory, path)
                    alt_logits, alt_bend = self.actor.hazard(alt_mem, alt_path)
                    probs = [float(x.float().sigmoid()) for x in (logits,alt_logits)]
                    def signed(h):
                        v = torch.nn.functional.normalize(torch.diff(h[:,-3:].float(),dim=1),dim=-1,eps=1e-5)
                        return v[:,-1] - v[:,-2]
                    cosine = torch.nn.functional.cosine_similarity(signed(path),signed(alt_path))
                    plans = [self.actor.native(self.actor.plan(m)[0].float())[0] for m in (memory, alt_mem)]
                    u = uniform(self.case, t//12, phase)
                    if self.actor.method == "fixed":
                        launch = phase == 6
                    else:
                        launch = phase == 10 or u < probs[int(self.rule=="other_clock")]
                    self.trace["candidate"].append(t)
                    self.trace["p"].append(probs)
                    self.trace["bend"].append([float(bend),float(alt_bend)])
                    self.trace["signed_cosine"].append(float(cosine))
                    self.trace["other_plan_l1"].append(float((plans[0]-plans[1]).abs().mean()))
                    self.trace["u"].append(u)
                    self.used = launch
                if launch:
                    self.plan = self.actor.native(self.actor.plan(memory)[0].float())[0].cpu().numpy()
                    self.trace["launch"].append(t)
                    self.trace["proposal"].append(self.plan.copy())
                    self.age = 0
        command = self.plan[self.age].copy()
        self.previous = command
        self.age += 1
        return command


def play(env, camera, actor, c, rule, tag, signature, obs):
    pair = PAIRS[c["pair"]]
    request = c["request"]
    official = next(r for r in pair if r[0] == c["origin"])
    assert camera.ids[camera.clean(obs["task"])] == official[1]
    policy = Crossed(actor, camera.language[pair[request][1]], camera.language[pair[1-request][1]], c, rule)
    start = [env.fingerprint(), array_hash(obs["img"]), array_hash(obs["wrist"]), array_hash(obs["state"])]
    q, imgs, acts, ticks, frames, wrists = [], [], [], [], [], []
    for t in range(obs["max_steps"]):
        z = yield obs["img"]
        q.append(obs["state"].copy())
        imgs.append(array_hash(obs["img"]))
        if t%4==0:
            frames.append(obs["img"][::2,::2])
            wrists.append(obs["wrist"][::2,::2])
            ticks.append(t)
        action = policy.command(z, obs["state"], t)
        acts.append(action)
        obs = yield action
        if obs["done"]:
            break
    frames.append(obs["img"][::2,::2]);wrists.append(obs["wrist"][::2,::2]);ticks.append(len(acts))
    env._send(dict(cmd="destination_record"))
    record=env._recv()
    flags=np.asarray(record["flags"],bool)
    assert flags.shape==(len(acts)+1,2) and not flags[:-1].any()
    assert not flags[-1].all()
    return dict(**c,tag=tag,lock=signature,request_name=pair[request][2],alternate_name=pair[1-request][2],
        start=start,q=q,img=imgs,a=acts,ticks=ticks,rgb=frames,wrist=wrists,flags=flags,clauses=record["clauses"],
        success=flags[-1,request],wrong=flags[-1,1-request],end=env.fingerprint(),**policy.trace)


@torch.inference_mode()
def run(root, count):
    spec=register(root);base=root/"goals";signature=sha(base/"protocol.json")
    cam=Camera(root/"inputs", Path(os.environ["INERTIA_V1C"]))
    torch.set_num_threads(2)
    pool=ThreadPoolExecutor(count)
    def make(i):return Sim(port=23820+i,server=str(root/"goal_code/server.py"),log=str(base/"logs"/f"physics_{i}.log"))
    envs=list(pool.map(make,range(count)))
    try:
        for seed in spec["seeds"]:
            for method,rule in spec["arms"]:
                tag=f"{method}_{seed}_{rule}"
                folder=base/"native"/tag;folder.mkdir(parents=True,exist_ok=True)
                model=JointActor(method).cuda().eval()
                weight=root/"models"/f"{method}_{seed}.pt"
                model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["state"])
                jobs=[(c,folder/f"{c['pair']}_{c['origin']}_{c['init']}_{c['request']}.npz") for c in spec["cases"]]
                jobs=[j for j in jobs if not j[1].is_file()]
                for start in range(0,len(jobs),count):
                    items=jobs[start:start+count]
                    def reset(item):
                        i,(case,_)=item
                        return envs[i].fresh_reset("goal",case["origin"],case["init"])
                    obs=list(pool.map(reset,enumerate(items)))
                    sessions={i:play(envs[i],cam,model,c,rule,tag,signature,x) for i,((c,_),x) in enumerate(zip(items,obs))}
                    images={i:next(g) for i,g in sessions.items()}
                    while images:
                        ids=list(images)
                        features=cam.encode([images[i] for i in ids])
                        cmd=[sessions[i].send(z) for i,z in zip(ids,features)]
                        results=list(pool.map(lambda ia:envs[ia[0]].step(ia[1]),zip(ids,cmd)))
                        for i,x in zip(ids,results):
                            try:images[i]=sessions[i].send(x)
                            except StopIteration as done:
                                save=items[i][1];store(save,done.value);del images[i]
                                print(tag,save.stem,len(done.value["a"]),bool(done.value["success"]),flush=True)
                del model
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    assert len(list((base/"native").glob("*/*.npz")))==288
    (base/"native.complete").write_text("288 physical competing-destination trajectories\n")


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))

