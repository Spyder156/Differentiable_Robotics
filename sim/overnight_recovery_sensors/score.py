"""Join immutable sensor predictions to observed branches and audit command-matched siblings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def save(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def lock(base):
    p=base/"sensor_readout"
    with np.load(p/"inputs.npz") as v:
        lookup=v["lookup"]
    source=np.concatenate([np.load(f) for f in sorted((p/"features").glob("*.npy"))])
    ext=source[lookup[:,0]];wrist=source[lookup[:,1]]
    hist_sha=hashlib.sha256(ext[:240].tobytes()).hexdigest()
    expected=read(base/"recovery_credit/camera_receipt.json")["embedding"]
    with np.load(base/"recovery_replication/embedding.npz") as v:
        assert np.array_equal(ext[240:],v["z"])
    assert hist_sha==expected
    fitted=read(p/"fits/predictions.json")
    assert fitted["protocol"]==sha(p/"protocol.json") and len(fitted["rows"])==330
    save(p/"decision_lock.json",dict(forecasts=sha(p/"fits/predictions.json"),readouts={f.name:sha(f)for f in sorted((p/"fits").iterdir())},
               protocol=sha(p/"protocol.json"),rows=sha(p/"rows.json"),inputs=sha(p/"inputs.npz"),
               historical_exterior_exact=hist_sha,replication_exterior_exact=hashlib.sha256(ext[240:].tobytes()).hexdigest(),
               wrist=hashlib.sha256(wrist.tobytes()).hexdigest(),unique_images=len(source),
               observation_rows=330,visually_encoded_frames=13200,history_length=20,uncertainty="Exploratory; prior cohorts already reported. No new outcomes."))


def intervals(diff,task,draws):
    names=sorted(set(task))
    counts=np.array([(task==k).sum()for k in names])
    sums=np.array([diff[task==k].sum()for k in names])
    est=sums[draws].sum(1)/counts[draws].sum(1)
    return (np.quantile(est,[.025,.975])*100).tolist()


def run(base):
    p=base/"sensor_readout";receipt=read(p/"decision_lock.json")
    assert sha(p/"fits/predictions.json")==receipt["forecasts"]
    rows=read(p/"rows.json")[60:];fitted=read(p/"fits/predictions.json");ids=[r["id"]for r in rows]
    assert fitted["rows"][60:]==ids
    scores={k:np.asarray(v)[60:] for k,v in fitted["scores"].items() if not k.startswith(("mixer11","mixer22","mixer33"))}
    goals=read(base/"recovery_credit/goals.json")|read(base/"recovery_replication/native_goals.json")
    orig=read(base/"modality_fork/predictions.json");inds=[orig["ids"].index(k)for k in ids]
    for model in ("adapted_turn","adapted_direct"):
        scores[model]=np.asarray(orig["models"][model]["actual"]).mean(0)[inds]
    carry=np.array([goals[k]["carry"]for k in ids]);retry=np.array([goals[k]["decision"]for k in ids]);gain=retry-carry
    task=np.array([r["task"]for r in rows]);hidden=np.array([r["heldout"]for r in rows]);mode=np.array([r["mode"]for r in rows])
    with np.load(p/"inputs.npz")as sensor: actions=sensor["actions"][60:];ticks=sensor["ticks"][60:]
    groups={}
    for name,subset in (("original",np.arange(180)),("replication",np.arange(180,270))):
        samples=[]
        for i in subset:
            if mode[i]=="nominal":continue
            candidates=[j for j in subset if mode[j]=="nominal" and task[j]==task[i] and rows[j]["initial"]==rows[i]["initial"]]
            assert len(candidates)==1
            j=candidates[0]
            assert np.array_equal(actions[i],actions[j]) and np.array_equal(ticks[i],ticks[j]) and rows[i]["instruction"]==rows[j]["instruction"]
            if gain[i]*gain[j]<0:samples.append((i,j))
        assert len(samples)==({"original":16,"replication":12}[name])
        for exposure,mask in (("all",np.ones(len(rows),bool)),("familiar",~hidden),("excluded",hidden)):
            ix=subset[mask[subset]]; tt=task[ix];nn=len(set(tt))
            draws=np.random.default_rng(4913).integers(0,nn,(10000,nn))
            pairs=np.array([(i,j)for i,j in samples if mask[i]],dtype=int).reshape(-1,2)
            group={};record={};cells=[]
            for task_id in sorted(set(tt)):
                for mv in sorted(set(mode[ix])):
                    ci=ix[(tt==task_id)&(mode[ix]==mv)]
                    assert len(ci)==(4 if name=="original" else 2)
                    cells.append(ci)
            for model,pred in scores.items():
                half=np.zeros(len(rows),bool);blind=0.
                for ci in cells:
                    sorted_i=sorted(ci,key=lambda i:(-pred[i],ids[i]))
                    half[sorted_i[:len(ci)//2]]=True
                    blind+=float(carry[ci].sum()+(pred[ci]>0).mean()*gain[ci].sum())
                automatic=pred>0
                a=np.where(automatic,retry,carry);h=np.where(half,retry,carry)
                record[model]=(a[ix],h[ix])
                if len(pairs):
                    i,j=pairs.T; signed_gap=(pred[i]-pred[j])*gain[i]
                    sibling=dict(n=len(i),wins=int((signed_gap>0).sum()),ties=int((signed_gap==0).sum()),
                                both_correct=int(((automatic[i]==(gain[i]>0))&(automatic[j]==(gain[j]>0))).sum()))
                else:sibling=dict(n=0,wins=0,ties=0,both_correct=0)
                group[model]=dict(goals=int(a[ix].sum()),calls=int(automatic[ix].sum()),half_goals=int(h[ix].sum()),
                                  half_calls=int(half[ix].sum()),same_cell_random=blind,siblings=sibling,
                                  rates_by_task={t:[int(a[ix[tt==t]].sum()),int(h[ix[tt==t]].sum()),int((tt==t).sum())]for t in sorted(set(tt))})
            comparisons={}
            for family in ("linear","gaussian","mixer"):
                contrasts=[(family+"/"+l,family+"/"+r) for l,r in (("exterior","fingers"),("exterior_fingers","fingers"),("wrist","exterior"),("exterior_wrist","exterior"),("exterior_wrist_fingers","fingers"))]
                contrasts.extend([(family+"/fingers","adapted_direct"),(family+"/exterior","goal"),(family+"/wrist","goal")])
                for l,r in contrasts:
                    stats={}
                    for rule,diff in zip(("positive","half"),(a-b for a,b in zip(record[l],record[r]))):
                        stats[rule]=dict(difference_pp=float(diff.mean()*100),wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                                         paired_instruction_95=intervals(diff,tt,draws))
                    if len(pairs):
                        i,j=pairs.T
                        def correct(model):
                            gap=(scores[model][i]-scores[model][j])*gain[i]
                            return (gap>0).astype(float)+.5*(gap==0)
                        diff=correct(l)-correct(r)
                        dd=np.random.default_rng(5071).integers(0,len(set(task[i])),(10000,len(set(task[i]))))
                        stats["sibling_rank"]=dict(difference_pp=float(100*diff.mean()),paired_instruction_95=intervals(diff,task[i],dd))
                    comparisons[l+" vs "+r]=stats
            groups[name+"/"+exposure]=dict(n=len(ix),tasks=sorted(set(tt)),both=int((carry[ix]*retry[ix]).sum()),
                    recover_only=int((gain[ix]>0).sum()),carry_only=int((gain[ix]<0).sum()),carry=int(carry[ix].sum()),retry=int(retry[ix].sum()),
                    blind_half_expected=float((carry[ix]+retry[ix]).sum()/2),opposite_sibling_ids=[[ids[i],ids[j]]for i,j in pairs],
                    informative_tasks=len(set(task[pairs[:,0]])),informative_layouts=len(set(pairs[:,1])),
                    models=group,comparisons=comparisons)
    save(p/"scores.json",dict(status="Observed exploratory reanalysis",lock=receipt["forecasts"],groups=groups))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("base",type=Path);parser.add_argument("stage",choices=("lock","evaluate"))
    args=parser.parse_args();(lock if args.stage=="lock" else run)(args.base)
