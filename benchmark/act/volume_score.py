"""Verify registered ACT terminal-experience trials and score the six held panels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS=("native_return","geometry_return")
DOSES=(0,160,1280)


def read(p):
    return json.loads(p.read_text())


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def save(p,data):
    part=p.with_suffix(".part")
    part.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    part.replace(p)


def verify_trial(folder,c,arm,behavior,pass_index,identities):
    file=folder/(c["id"]+".npz")
    r=read(file.with_suffix(".json"))
    if (r["case_id"]!=c["id"] or r["arm"]!=arm or int(r["noise"])!=c["noise"]
            or r["checkpoint_sha256"]!=behavior or digest(file)!=r["raw_sha256"]):
        raise ValueError(f"Trial provenance differs at {file}")
    with np.load(file,allow_pickle=False) as d:
        n=len(d["action"])
        launches=d["launch"]
        sign=1 if r["success"] else -1
        if (len(launches)!=r["plans"] or n!=r["controls"] or n>c["horizon"]
                or (sign<0 and n!=c["horizon"]) or len(launches)==0 or launches[0]!=0
                or not np.all(np.diff(launches)>0) or launches[-1]>=n):
            raise ValueError(f"Invalid recorded control sequence at {file}")
        if not r["goals"] or bool(all(r["goals"]))!=bool(r["success"]):
            raise ValueError(f"Official goal mismatch at {file}")
        if not np.all(d["coefficient"]==sign) or len(d["coefficient"])!=len(launches):
            raise ValueError(f"Chunk sign or count mismatch at {file}")
        if pass_index is not None and (len(d["z"])!=len(launches) or len(d["zlp"])!=len(launches)):
            raise ValueError(f"Behavior sampling mismatch at {file}")
    initial=(r["initial_sha256"],r["sensors_sha256"])
    if identities.setdefault((pass_index,c["id"]),initial)!=initial:
        raise ValueError(f"Initial physics or stereo differed at {file}")
    return r


def comparison(left,right,roster):
    units={}
    gains=losses=0
    for c in roster:
        delta=left[c["id"]]-right[c["id"]]
        gains+=delta>0
        losses+=delta<0
        units.setdefault((c["suite"],c["task"]),[]).append(delta)
    tasks=np.array([np.mean(values) for values in units.values()])
    rng=np.random.default_rng(884)
    interval=np.quantile(rng.choice(tasks,(5000,len(tasks))).mean(1),[.025,.975])
    return dict(gains=gains,losses=losses,difference_pp=float(100*tasks.mean()),
                instruction_interval_pp=(100*interval).tolist(),between_task_variation=bool(np.ptp(tasks)>0))


def plot_curve(summary,target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6.5,3.75),layout="constrained")
    labels=("Fixed chunks + outcome","Motion chunks + outcome")
    for arm,label,color in zip(ARMS,labels,("#a16a1c","#167461")):
        rates=[100*summary[f"{arm}_{dose}"]["solves"]/80 for dose in DOSES]
        ax.plot(DOSES,rates,"o-",label=label,color=color)
    ax.set(xlabel="Additional robot episodes after the 40,000-update policy",ylabel="Held task success (%)",
           xticks=DOSES,ylim=(-3,103))
    ax.grid(axis="y",alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(target,dpi=170)
    plt.close(fig)


def verify(root):
    study=root/"volume"
    completion=read(study/"native_complete.json")
    if completion["status"]=="skipped":
        save(study/"verified.json",dict(status="skipped",reason=completion["reason"],
                                       producer_sha256=digest(study/"native_complete.json")))
        return
    enrollment=read(study/"enrollment.json")
    lock=read(study/"weights_locked.json")
    if (lock["enrollment"]!=digest(study/"enrollment.json") or lock["protocol"]!=digest(study/"code/volume_protocol.json")
            or digest(study/"weights_locked.json")!=completion["weight_lock_sha256"]):
        raise ValueError("Registration or weight lock differs")
    initial={}
    source_summary={}
    held_summary={}
    effects={}
    scores={}
    exported=[]
    for arm in ARMS:
        base=root/"models"/f"{arm}_40000.pt"
        behavior=digest(base)
        if behavior!=lock["weights"][f"{arm}_0"]:
            raise ValueError("Starting motor differs from the frozen parent")
        source_summary[arm]=[]
        for wave, rows in enumerate(enrollment["source"]):
            records=[]
            for offset in range(0,len(rows),8):
                volume=wave*len(rows)+offset+8
                group=rows[offset:offset+8]
                mark=study/"updates"/arm/f"episodes_{volume:04d}.json"
                update=read(mark)
                if (update["before"]!=behavior or update["after"]!=digest(mark.with_suffix(".pt"))
                        or update["case_ids"]!=[c["id"] for c in group] or update["conditional_action_drift"]!=0):
                    raise ValueError(f"Invalid terminal update at {mark}")
                for c,term in zip(group,update["episode_terms"],strict=True):
                    obs=verify_trial(study/"runs/source"/arm/f"pass{wave}",c,arm,behavior,wave,initial)
                    if (term["id"]!=c["id"] or term["coefficient"]!=2*int(obs["success"])-1
                            or obs["plans"]!=term["openings"]):
                        raise ValueError("Actual signed term did not match the source outcome")
                    records.append(obs)
                behavior=update["after"]
            source_summary[arm].append(dict(pass_index=wave,episodes=len(records),
                                            solves=sum(r["success"] for r in records),
                                            chunks=sum(r["plans"] for r in records)))
        for dose in DOSES:
            name=f"{arm}_{dose}"
            if dose and digest(study/"models"/(name+".pt"))!=lock["weights"][name]:
                raise ValueError("Supplementary weights were not retained")
            by_suite={}
            values={}
            for c in enrollment["held"]:
                r=verify_trial(study/"runs/held"/arm/str(dose),c,arm,lock["weights"][name],None,initial)
                values[c["id"]]=r["success"]
                by_suite[c["suite"]]=by_suite.get(c["suite"],0)+r["success"]
                exported.append(dict(arm=arm,additional_source_episodes=dose,case_id=c["id"],success=r["success"],
                                     control_steps=r["controls"],plans=r["plans"],initial_sha256=r["initial_sha256"],
                                     checkpoint_sha256=r["checkpoint_sha256"],raw_sha256=r["raw_sha256"]))
            held_summary[name]=dict(solves=sum(values.values()),starts=len(values),by_suite=by_suite)
            scores[name]=values
    for dose in DOSES:
        effects[f"geometry_minus_fixed_at_{dose}"]=comparison(scores[f"geometry_return_{dose}"],
                                                               scores[f"native_return_{dose}"],enrollment["held"])
        if dose:
            for a in ARMS:
                effects[f"{a}_extra_{dose}_minus_original"]=comparison(scores[f"{a}_{dose}"],scores[f"{a}_0"],enrollment["held"])
    if (sum(v["episodes"] for rows in source_summary.values() for v in rows)!=2560 or len(exported)!=480
            or len(initial)!=1360):
        raise ValueError("Incomplete physical study")
    dest=study/"held.csv"
    tmp=dest.with_suffix(".part")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(exported[0]))
        w.writeheader();w.writerows(exported)
    tmp.replace(dest)
    save(study/"scores.json",dict(source=source_summary,held=held_summary,comparisons=effects))
    plot_curve(held_summary,study/"success_by_episodes.png")
    save(study/"verified.json",dict(status="complete",held=480,source=2560,
                                   weights_sha256=digest(study/"weights_locked.json"),
                                   scores_sha256=digest(study/"scores.json"),csv_sha256=digest(dest)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("act_root",type=Path)
    verify(p.parse_args().act_root)
