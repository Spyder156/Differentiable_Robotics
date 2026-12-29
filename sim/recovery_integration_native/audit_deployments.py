"""Independently check physical starts, actuator commands and elected planner calls."""
import argparse
import json
from pathlib import Path
import numpy as np

def arrays(p):
    with np.load(p)as f:
        row={k:f[k]for k in ("a","q","prev","ticks","launch","proposal","initial","fork","physics","q_hash","front_hash","wrist_hash","success","steps")}
        row["actor_sha256"]=str(f["actor_sha256"]) if "actor_sha256" in f else ""
        row["gate_sha256"]=str(f["gate_sha256"]) if "gate_sha256" in f else ""
        row["stale_error"]=float(f["old_history_reissue_max_abs"]) if "old_history_reissue_max_abs" in f else None
        return row

def compare(x,b,policy,model_changed=False):
    n=len(x['a']);f=int(x['fork']);t=np.arange(n);expected=np.arange(0,n,10)
    assert n==int(x['steps']) and np.array_equal(x['ticks'],t)
    assert np.all(np.isfinite(x['a']))and x['a'].shape==(n,7)
    assert np.all(np.abs(x['a'])<=1.000001)and np.isin(x['a'][:,6],[-1,1]).all()
    assert np.array_equal(x['prev'][1:],x['a'][:-1])and np.array_equal(x['prev'][0],np.zeros(7))
    if f>=0:
        assert f%10==5 and f<n;expected=np.sort(np.r_[expected,f])
    assert np.array_equal(x['launch'],expected)and x['proposal'].shape==(len(expected),20,7),(policy,f,n,x['launch'])
    launch_index=np.searchsorted(expected,t,side="right")-1
    decoded=x['proposal'][launch_index,t-expected[launch_index]].copy()
    if policy=="intent_late_reflex" and f>=0:
        decoded[f:min(n,f+8)]=np.array([0,0,.85,0,0,0,-1],dtype=decoded.dtype)
    assert np.array_equal(decoded,x['a']),(policy,f,"applied actions disagree with the recorded plan and intervention")
    scalar_equal=str(x['initial'])==str(b['initial']);k=0 if model_changed else(f if f>=0 else min(n,len(b['a'])))
    observed={"a":np.flatnonzero((x['a'][:k]!=b['a'][:k]).any(1))}
    for name in ("physics","q_hash","front_hash","wrist_hash"):
        observed[name]=np.flatnonzero(x[name][:k+1]!=b[name][:k+1])
    dif={name:len(value) for name,value in observed.items()}
    return dict(success=int(x['success']),steps=n,queries=len(expected),elective=int(f>=0),initial=scalar_equal,
                compared_prefix=k,fork=f,pre=dif,positions={name:value.tolist() for name,value in observed.items() if len(value)})

def digest(path):
    import hashlib
    with path.open("rb")as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b""):h.update(block)
    return h.hexdigest()

def neutral_parity(root):
    keys=("a","q","prev","z","ticks","launch","proposal","physics","q_hash","front_hash","wrist_hash",
          "frames","rgb","wrist","truth_grasp","truth_touch","truth_rise","truth_clauses","initial","success")
    rows=[]
    for stage in ("early","late"):
        for fn in sorted((root/"intent/test"/(stage+"_neutral")).glob("*.npz")):
            baseline=root/"test/sealed"/(fn.stem+"_"+stage+"_refresh.npz")
            with np.load(fn)as a,np.load(baseline)as b:
                differences=[k for k in keys if not np.array_equal(a[k],b[k])]
                rows.append(dict(id=fn.stem,stage=stage,steps=int(a["steps"]),different_fields=differences,
                                 neutral_sha=digest(fn),fresh_sha=digest(baseline)))
    report=dict(rows=rows,total=len(rows),exact_whole_trajectory=sum(not r["different_fields"] for r in rows),
                fields=keys,native_controls=sum(r["steps"] for r in rows))
    if len(rows)==36:
        (root/"intent/neutral_parity.json").write_text(json.dumps(report,indent=2)+"\n")
    return report

def run(root,partial):
    p=json.loads((root/"protocol.json").read_text());ctl=json.loads((root/"controls_protocol.json").read_text())
    cases=[r['id']for r in p['rows']if r['split']=='test'];stats={};records={}
    models=root.parent/"model";declared={}
    for cohort in ("ordinary","corrected"):
        for seed in (11,22,33):
            tag=f"{cohort}_{seed}";weight=models/"models"/(tag+".pt")
            declared[tag]=digest(weight)
            assert declared[tag]==json.loads(weight.with_suffix(".json").read_text())["checkpoint_sha256"]
    option_weight=digest(root/"intent/models/option11.pt")
    assert option_weight==json.loads((root/"intent/models/weights_lock.json").read_text())["checkpoint"]
    ordinary_gate=digest(models/"gates/gates.pt");option_gate=digest(root/"intent/gates/gates.pt")
    assert option_gate==json.loads((root/"intent/gates/weights_lock.json").read_text())["weights"]
    neutral_ids=[]
    grouped={r['id']:r for r in p['rows']if r['split']=='test'};tasks=sorted({r['task_name']for r in grouped.values()})
    layouts=p["layouts"]["test"];modes=["nominal","offset_near","offset_far","slick","slip"]
    for rid,row in grouped.items():
        if row["mode"]==modes[(tasks.index(row["task_name"])+2*layouts.index(row["init"]))%5]:neutral_ids.append(rid)
    def files(condition,ids,path,base,actor_sha,gate_sha="",changed=False):
        tally=dict(expected=len(ids),completed=0,success=0,steps=0,calls=0,elective=0,initial_mismatch=0,
                   compared_observations=0,compared_controls=0,all_modalities_equal=0,consumed_inputs_and_physics_equal=0,nonidentical={},rows=[])
        tally.update(actor_sha256=actor_sha,gate_sha256=gate_sha)
        if condition.endswith("_stale"):tally["old_history_reissue"]={}
        for rid in ids:
            file=path(rid);baseline=base(rid)
            if not file.exists() or not baseline.exists():
                if partial:continue
                raise FileNotFoundError(file)
            rel=str(file.relative_to(root));row=arrays(file)
            assert (row["actor_sha256"],row["gate_sha256"])==(actor_sha,gate_sha),rel
            proof=compare(row,arrays(baseline),condition,changed)
            if condition.endswith("_stale") and proof['fork']>=0:
                assert np.isfinite(row["stale_error"])
                tally["old_history_reissue"][rid]=row["stale_error"]
            if not proof['initial']:tally['initial_mismatch']+=1
            tally['compared_controls']+=proof['compared_prefix'];tally['compared_observations']+=proof['compared_prefix']+1
            tally['all_modalities_equal']+=not any(proof['pre'].values())
            tally['consumed_inputs_and_physics_equal']+=not any(proof['pre'][k] for k in ('a','physics','front_hash','q_hash'))
            for k,d in proof['pre'].items():
                if d:
                    positions=proof['positions'][k]
                    tally['nonidentical'].setdefault(k,[]).append(dict(id=rid,ticks=d,positions=positions,
                        at_invocation=(proof['fork']>=0 and proof['fork'] in positions)))
            tally['completed']+=1;tally['success']+=proof['success'];tally['steps']+=proof['steps']
            tally['calls']+=proof['queries'];tally['elective']+=proof['elective'];tally['rows'].append(rid)
            records[rel]=digest(file)
        stats[condition]=tally
    original=lambda k:root/"test/sealed"/(k+"_carry.npz")
    fixed_corrected=lambda k:root/"test/live/corrected_11_fixed"/(k+".npz")
    for s in (11,22,33):
        for tag in ("ordinary","corrected"):
            cond=f"{tag}_{s}_fixed";files(cond,cases,lambda k,c=cond:root/"test/live"/c/(k+".npz"),original,declared[f"{tag}_{s}"],changed=True)
    for m in ("signed","direct","always_early","always_late"):
        cond="corrected_11_"+m;files(cond,cases,lambda k,c=cond:root/"test/live"/c/(k+".npz"),fixed_corrected,
                                     declared["corrected_11"],ordinary_gate if m in ("signed","direct") else "")
    for m in ("early_stale","late_stale"):
        files(m,ctl["stale_cases"],lambda k,c=m:root/"test/stale"/(k+"_"+c+".npz"),original,p["actor_sha256"])
    for m in ("early_active","late_active","signed","direct","early_neutral","late_neutral","late_reflex"):
        ids=neutral_ids if m.endswith("neutral")else ctl["stale_cases"]if m=="late_reflex"else cases
        files("intent_"+m,ids,lambda k,c=m:root/"intent/test"/c/(k+".npz"),original,option_weight,
              option_gate if m in ("signed","direct") else "")
    source=json.loads((root/"intent/protocol.json").read_text())["calibration"]
    for m in ("carry","early_active","late_active"):
        ids=[r['id']for r in source]
        files("calibration_"+m,ids,lambda k,c=m:root/"intent/calibration"/c/(k+".npz"),lambda k:root/"intent/calibration/carry"/(k+".npz"),option_weight)
    logged={r['name']:r['sha']for r in map(json.loads,(root/"transfer.jsonl").read_text().splitlines())}
    assert all(logged[k]==v for k,v in records.items())
    out=dict(groups=stats,hashes=records,completed=sum(x['completed']for x in stats.values()),
             expected=sum(x['expected']for x in stats.values()),native_actions=sum(x['steps']for x in stats.values()),
             original_protocol=digest(root/"protocol.json"),persistent_protocol=digest(root/"intent/protocol.json"),partial=partial)
    if not partial:
        parity=neutral_parity(root);assert parity["total"]==36
        out["neutral_control"]=dict(exact_whole_trajectory=parity["exact_whole_trajectory"],trials=parity["total"],
                                    receipt_sha=digest(root/"intent/neutral_parity.json"))
    name="deployments_partial.json"if partial else"deployments_verified.json"
    tmp=root/(name+".part");tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(root/name)
    print(out["completed"],out["expected"],out["native_actions"])

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("root",type=Path);ap.add_argument("--partial",action="store_true")
    a=ap.parse_args();run(a.root,a.partial)
