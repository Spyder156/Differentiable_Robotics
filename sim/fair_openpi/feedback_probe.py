"""Compare true and self-generated previous commands on identical held demonstration observations."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from bank import ROOT, Encoded
from deploy import Policy
from mini import H, MODES


def validation():
    rows = json.loads((ROOT/"episodes.json").read_text())
    selected = {}
    for row in sorted(rows, key=lambda r:r["id"]):
        if row["split"] == "validation":
            selected.setdefault(row["task"], row)
    names = {r["task_index"]:r["task"] for r in map(json.loads,(ROOT/"public_tasks.jsonl").read_text().splitlines())}
    encoder = Encoded(json.loads((ROOT/"normalization.json").read_text()))
    episodes = []
    for task, row in sorted(selected.items()):
        with np.load(ROOT/"data"/f"ep{row['id']}.npz") as z:
            q=encoder.scaled(z["q"],"q")
            ids, masks = zip(*(encoder.prompt(names[task], qi) for qi in q))
            episodes.append(dict(task=task, episode=row["id"], rgb=z["rgb"], q=q, ids=np.stack(ids),
                                 masks=np.stack(masks), a=z["a"]))
    return encoder, episodes


def run(policy, encoder, episodes, seed):
    # Both feedback conditions go through the same kernel with repeated sensor features.
    rec = [np.zeros((2,len(e["a"]),7), "f") for e in episodes]
    for t in range(0, max(len(e["a"]) for e in episodes), 8):
        features = {k:[] for k in ("rgb","q","ids","masks","expert","self","noise")}
        for i,e in enumerate(episodes):
            indices = np.clip(t+np.arange(-8,1,2), 0, len(e["a"])-1)
            for key in ("rgb","q","ids","masks"):
                features[key].append(e[key][indices])
            for key, prior in (("expert", e["a"]), ("self",rec[i][1])):
                previous = prior[np.maximum(indices-1,0)].copy()
                previous[indices==0] = 0
                features[key].append(encoder.scaled(previous,"a"))
            rng=np.random.default_rng([17741, int(e["episode"]),t])
            features["noise"].append(rng.standard_normal((H,32),dtype=np.float32))
        v={k:np.stack(values) for k,values in features.items()}
        vision=policy.vision(policy.params,v["rgb"])
        both=lambda a:jnp.concatenate((a,a),axis=0)
        z=policy.core(policy.params,both(vision),both(v["q"]),np.concatenate((v["expert"],v["self"])),
                      both(v["ids"]),both(v["masks"]),both(v["noise"]))
        pred=encoder.physical(z).reshape(2,len(episodes),H,7)
        for i,e in enumerate(episodes):
            count=min(8,len(e["a"])-t)
            if count>0:
                rec[i][:,t:t+count]=pred[:,i,:count]
    output=[]
    for e,actions in zip(episodes,rec):
        row=dict(mode=policy.mode,seed=seed,task=e["task"],episode=e["episode"],steps=len(e["a"]),
                 max_forecast_change=float(abs(actions[0]-actions[1]).max()))
        for label, start in (("all",0),("last_quarter",3*len(e["a"])//4)):
            gt=e["a"][start:]
            row[label] = dict(arm_mae=abs(actions[:,start:,:6]-gt[None,:,:6]).mean((1,2)).tolist(),
                              jaw_accuracy=((actions[:,start:,6]>=0)==(gt[None,:,6]>=0)).mean(1).tolist())
        output.append(row)
    return output


def main():
    import flax.nnx as nnx
    import jax
    encoder,episodes = validation()
    assert len(episodes) == 28
    output = []
    for mode in MODES:
        policy = Policy(mode,11)
        def evaluate(params,eye,q,prev,ids,mask,noise):
            model=nnx.merge(policy.graph,params,policy.rest)
            prefix,valid,_=model.encode(eye,q,prev,ids,mask)
            return model.sample(prefix,valid,noise,4)
        policy.core=jax.jit(evaluate)
        for seed in (11,22,33):
            path=ROOT/"runs"/f"{mode}_{seed}"/"step38400.msgpack"
            policy.load(path)
            rows=run(policy,encoder,episodes,seed)
            if mode in ("stock","stock_matched"):
                assert max(r["max_forecast_change"] for r in rows) <= 1.e-5
            output.extend(rows)
            print(mode, seed, np.mean([r["all"]["arm_mae"] for r in rows],axis=0),flush=True)
    summary={}
    for mode in MODES:
        rows=[r for r in output if r["mode"]==mode]
        summary[mode]={}
        for stage in ("all","last_quarter"):
            a=np.array([r[stage]["arm_mae"] for r in rows])
            j=np.array([r[stage]["jaw_accuracy"] for r in rows])
            deltas=(a[:,1]-a[:,0]).reshape(3,28).mean(0)
            ids=np.random.default_rng(751207).integers(28,size=(10000,28))
            summary[mode][stage]=dict(arm_mae=a.mean(0).tolist(),jaw_accuracy=j.mean(0).tolist(),
                    delta_interval=np.quantile(deltas[ids].mean(1),[.025,.975]).tolist())
    tmp=ROOT/"feedback_results.part"
    tmp.write_text(json.dumps(dict(order=["expert previous commands","recursive policy previous commands"],
                                   summary=summary,rows=output),indent=2)+"\n")
    tmp.replace(ROOT/"feedback_results.json")
    (ROOT/"feedback.complete").touch()


if __name__=="__main__":
    main()

