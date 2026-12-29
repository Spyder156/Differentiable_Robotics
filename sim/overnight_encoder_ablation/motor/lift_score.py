"""Compare alternate continuations only after auditing the entire shared physical prefix."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    tmp=path.with_suffix(".part");tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)


def summarize(rows):
    if not rows:return dict(n=0)
    bytask=defaultdict(list)
    for r in rows:bytask[r["suite"],r["task"]].append(r["ordered_goal"]-r["static_goal"])
    sums=np.array([sum(v) for v in bytask.values()])
    sizes=np.array([len(v) for v in bytask.values()])
    ix=np.random.default_rng(317).integers(0,len(sums),(10000,len(sums)))
    samples=sums[ix].sum(1)/sizes[ix].sum(1)
    return dict(n=len(rows),tasks=len(bytask),ordered=sum(r["ordered_goal"] for r in rows),
        static=sum(r["static_goal"] for r in rows),ordered_only=sum(r["ordered_goal"]>r["static_goal"] for r in rows),
        static_only=sum(r["static_goal"]>r["ordered_goal"] for r in rows),task_interval=np.quantile(samples,[.025,.975]).tolist())


def score(root):
    home=root/"lift_fork";lock=home/"protocol.json";plan=json.loads(lock.read_text())
    assert (home/"native.complete").is_file() and len(plan["jobs"])==180
    rows=[];placebos=[];untriggered=[];sources={};files={};expected=set()
    for job in plan["jobs"]:
        a=job["source"];other="static" if a=="ordered" else "ordered"
        original=root/a/"native"/(job["tag"]+".npz")
        assert sha(original)==job["reference"]
        sources[job["tag"]]=job["reference"]
        with np.load(original) as ref:
            terms=ref["terminals"];hit=np.flatnonzero((ref["grasp"][:,terms] & (ref["rise"][:,terms]>=.025)).any(1))
            first=int(hit[0]) if hit.size else None
            assert first==job["first_lift"]
            k=(int(np.ceil(first/10))*10) if first is not None else None
            if k is not None and k>=int(ref["steps"]):k=None
            assert k==job["trigger"]
            prefix={name:job[name] for name in ("suite","task","init","seed","source","tag")}
            base_goal=int(ref["success"])
            if k is None:
                untriggered.append(dict(**prefix,source_goal=base_goal,first_lift=first))
                continue
            for dest in ([other,a] if job["placebo"] else [other]):
                p=home/"native"/(job["tag"]+"_to_"+dest+".npz");expected.add(p.name)
                files[p.name]=sha(p)
                with np.load(p) as new:
                    assert new["actor"].item()==f"{dest}_{job['seed']}" and new["lock"].item()==sha(lock)
                    assert new["reference"].item()==job["reference"] and new["checkpoint"].item()==plan["weights"][new["actor"].item()]
                    assert int(new["trigger"])==k and int(new["recipient_encoding_from"])==max(0,k-11)
                    n=int(new["steps"])
                    assert np.array_equal(new["launch"],np.arange(0,n,10))
                    assert np.array_equal(new["a"],np.concatenate([v[:10] for v in new["proposal"]])[:n])
                    checks={"initial":np.array_equal(new["start"],ref["start"]),"commands":np.array_equal(new["a"][:k],ref["a"][:k])}
                    for key in ("q","img","pos","rise","pad","finger","grasp","fixed_finger","clauses"):
                        checks[key]=n>k and np.array_equal(ref[key][:k+1],new[key][:k+1])
                    goal=int(new["success"]);checks={name:bool(v) for name,v in checks.items()}
                    if a==dest:
                        exact=all(np.array_equal(ref[key],new[key]) for key in ("a","q","img","z","launch","proposal","success","end","end_img"))
                        placebos.append(dict(**prefix,exact=bool(exact),checks=checks,n=n))
                    else:
                        goals={a:base_goal,dest:goal}
                        rows.append(dict(**prefix,first_lift=first,query=k,ordered_goal=goals["ordered"],static_goal=goals["static"],
                            source_goal=base_goal,alternate_goal=goal,steps_from_query=n-k,match=all(checks.values()),checks=checks))
    assert sum(1 for _ in home.glob("native/*.npz"))==len(expected) and len(rows)+len(untriggered)==180
    assert all(r["exact"] for r in placebos),placebos
    groups={}
    for source in ("ordered","static","all"):
        eligible=[r for r in rows if source=="all" or r["source"]==source]
        groups[source]=dict(registered=len(eligible)+sum(source=="all" or r["source"]==source for r in untriggered),
            triggered=len(eligible),strict=summarize([r for r in eligible if r["match"]]),all_replayed=summarize(eligible))
    result=dict(primary="Whole native goal conditional on the same reached lift and scheduled query. Difference is temporal-camera continuation minus spatial-camera continuation. The intervention changes the camera and its paired trained ACT together.",registered_prefixes=180,
        swapped_native=len(rows),retained_archived=len(rows),untouched_no_trigger=len(untriggered),exact_prefixes=sum(r["match"] for r in rows),
        source_replay_controls=placebos,groups=groups,exceptions=[r["tag"] for r in rows if not r["match"]],
        library=dict(source_records=sources,new_native_tapes=files),protocol=sha(lock))
    write(home/"outcomes.json",dict(paired=rows,no_trigger=untriggered))
    write(home/"scores.json",result)


if __name__=="__main__":score(Path(sys.argv[1]))
