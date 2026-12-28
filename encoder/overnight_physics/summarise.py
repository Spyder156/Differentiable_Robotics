"""Aggregate archived paired native outcomes by instruction, keeping all seeds together."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

ARMS=["original","attention","attention_physical","displacement","observer"]
SEEDS=[11,22,33]
def read(p):return json.loads(p.read_text())
def dump(p,x):
    tmp=p.with_suffix(".partial");tmp.write_text(json.dumps(x,indent=1,allow_nan=False));tmp.replace(p)

def summary(values,groups):
    values=np.asarray(values);groups=np.asarray(groups);keys=np.unique(groups)
    task=np.array([values[groups==k].mean(0) for k in keys]);idx=np.random.default_rng(141110).integers(len(keys),size=(5000,len(keys)))
    boot=task[idx].mean(1);ci=np.quantile(boot,[.025,.975],axis=0)
    return dict(mean=task.mean(0).tolist(),low=ci[0].tolist(),high=ci[1].tolist(),groups=len(keys),observations=len(values))
def pair(report,values,groups,reference):
    return dict(rows={k:summary(v,groups) for k,v in values.items()},deltas={k:summary(v-values[reference],groups) for k,v in values.items() if k!=reference},reference=reference,**report)
def native(result,source,arms,lane="native_11",partial=False,custom_spec=None,locations=None,case_values=None):
    spec=custom_spec or read(source/"protocol.json");rc=[];records={a:[] for a in arms};groups=[];goals=[];latency={}
    for c in spec["cases"]:
        for g,ds in enumerate(c["goals"]):
            case=c["key"]+"_g"+str(g);files={n:(locations or {}).get(n,result/lane)/(case+"_"+n+".npz") for n in arms}
            if not all(p.exists() for p in files.values()):
                if partial:continue
                return None
            fingerprint=set();target_hash=set()
            for n,p in files.items():
                with np.load(p) as d:
                    q=d["q"];target=d["target_q"];error=(q[:,:3]-target[:3])*1000;jaw=np.abs(((q[:,6]-q[:,7])-(target[6]-target[7]))*1000)
                    dist=np.sqrt((error**2).sum(1)+(.5*jaw)**2);steps=np.cumsum(d["dt"])-1
                    out=[dist[-1],float(dist[-1]<=10),np.linalg.norm(error[-1]),jaw[-1],*dist[steps].tolist()]
                    records[n].append(out);latency.setdefault(n,[]).append(float(d["elapsed"]));fingerprint.add(str(d["fork"]));target_hash.add(str(d["received_goal"]))
            assert len(fingerprint)==len(target_hash)==1
            groups.append(c["suite"]+"/"+str(c["task"]));goals.append(ds["kind"]);rc.append(case)
    if not rc:return None
    vals={k:np.array(v) for k,v in records.items()};ref=arms[0]
    if case_values is not None:case_values.update(vals)
    out=pair(dict(columns=["final joint mm","10 mm hit","final XYZ mm","final jaw mm","leg1 mm","leg2 mm","leg3 mm","leg4 mm"],cases=rc,goals=goals,
        elapsed_s={k:np.mean(v).item() for k,v in latency.items()}),vals,groups,ref)
    out["tail_mm"]={k:np.quantile(v[:,0],[.5,.9,.99]).tolist() for k,v in vals.items()}
    return out

def audit(root):
    r=root/"results";output={};control=r/"raw_control_aligned/scores.npz"
    if (r/"fork_audit/complete.json").exists() and control.exists():
        c=np.load(control);sel=c["groups"]=="test";keys=c["key"][sel];g=["/".join(i.split("_")[-3:-1]) for i in keys];out={}
        for h in [4,8]:
            for reg in ("all","scene","mean_patch","local_patch"):
                for view in ("clean","shifted"):
                    data={"DINO":c[f"{h}_{reg}_{view}"][sel]}
                    for arm in ARMS:
                        entries=[]
                        for s in SEEDS:
                            with np.load(r/"fork_audit"/f"{arm}_{s}.npz") as z:entries.append(z[f"test_{h}_{view}_{reg}"])
                        data[arm]=np.mean(entries,axis=0)
                    out[f"{h}_{reg}_{view}"]=pair(dict(columns=["seven-way action accuracy","hand mm","jaw mm"]),data,g,"original")
        output["physical_forks"]=out
        exposure=c["task"][sel];by={}
        for label in sorted(set(exposure)):
            keep=exposure==label;values={"DINO":c["8_all_clean"][sel][keep]}
            for a in ARMS:
                ss=[]
                for seed in SEEDS:
                    with np.load(r/"fork_audit"/f"{a}_{seed}.npz") as f:ss.append(f["test_8_clean_all"][keep])
                values[a]=np.mean(ss,0)
            by[label]=pair(dict(columns=["seven-way accuracy","hand mm","jaw mm"]),values,np.asarray(g)[keep],"original")
        output["physical_fork_exposure"]=by
    if (r/"demo_audit/complete.json").exists():
        comparisons={}
        for mode in ["mixed","dense","sparse","mixed_no_action","mixed_wrong_time","mixed_no_action_wrong_time"]:
            for part in ["familiar","unseen"]:
                vals={}
                for arm in ARMS:
                    per_seed=[]
                    for seed in SEEDS:
                        data=read(r/"demo_audit"/f"{arm}_{seed}.json")["results"][part][mode];groups=sorted(data)
                        per_seed.append([[d["arm"],d["independent"]["all"]["arm"],d["grip"],d["goal_semantic_MSE"],d["forward_visual_R2"][-1],d["forward_eef_mm"][-1],d["forward_jaw_mm"][-1],d["state"]["rank"],d["increment"]["rank"]] for k in groups for d in [data[k]]])
                    vals[arm]=np.mean(per_seed,axis=0)
                comparisons[part+"_"+mode]=pair(dict(columns=["direct standardized arm MAE","independent standardized arm MAE","command sign accuracy","semantic CLS MSE","8-tick future camera R2","8-tick future hand mm","8-tick future jaw mm","state effective rank projected192","increment effective rank projected192"]),vals,groups,"original")
        output["demonstrations"]=comparisons
    if (r/"semantic_audit/complete.json").exists():
        values={}
        for mode in ("clean","optical","no_command","held_image"):
            vals={}
            for arm in ARMS:
                seedvals=[]
                for s in SEEDS:
                    p=r/"semantic_audit"/f"{arm}_{s}_scores.npz";a=np.load(p);y=a["test_"+mode+"_truth"].argmax(1);pred=a["test_"+mode+"_all"].argmax(1);seedvals.append((pred==y).astype(float))
                    keys=read(p.with_name(f"{arm}_{s}.json"))["order"]["test"];groups=[k.split("_")[0] for k in keys]
                vals[arm]=np.mean(seedvals,0)
            values[mode]=pair(dict(units="held white/red/neither classification accuracy"),vals,groups,"original")
        output["identity"]=values
    if (r/"evidence_audit/complete.json").exists():
        values={}
        for part in ["newlayout","newtask"]:
            for mode in ["clean","no_command","held_image"]:
                vals={}
                for arm in ARMS:
                    seeds=[]
                    for s in SEEDS:
                        data=read(r/"evidence_audit"/f"{arm}_{s}.json")["summary"][part+"_"+mode]["all"];keys=sorted(data["tasks"])
                        seeds.append([data["tasks"][k]["AP"] for k in keys])
                    vals[arm]=np.mean(seeds,0)
                values[part+"_"+mode]=pair(dict(columns=["actual finger contact AP","bilateral grasp AP","lifted while grasped AP"],prevalence=data["overall"]["prevalence"]),vals,keys,"original")
        output["contact_evidence"]=values
    if (r/"event_timing/complete.json").exists():
        allround={}
        for part in ("familiar","unseen"):
            for mode in ("clean","no_commands","held_image"):
                vals={}
                for a in ARMS:
                    v=[]
                    for s in SEEDS:
                        folder=r/"event_timing";z=np.load(folder/f"{a}_{s}.npz");t=np.array([e["task"] for e in read(folder/f"{a}_{s}.json")["rows"][part]])
                        ids=np.unique(t);acc=[]
                        for j in ids:
                            d=z[part+"_"+mode][t==j].sum(0);f1=2*d[:,0]/np.maximum(1,d[:,1]+d[:,2]);mae=z[part+"_"+mode+"_mae"][t==j].mean();acc.append([f1.mean(),*f1,mae,d[:,0].sum(),d[:,2].sum()])
                        v.append(acc)
                    vals[a]=np.mean(v,axis=0)
                allround[part+"_"+mode]=pair(dict(columns=["balanced signed switch F1 within two ticks","close F1","open F1","native action MAE","matched switch count per instruction","real switch count per instruction"]),vals,ids,"original")
        output["events"]=allround
    if (r/"optical_windows/complete.json").exists():
        vals={};ranks={}
        for a in ARMS:
            vv=[];rk=[]
            for s in SEEDS:
                base=r/"optical_windows";z=np.load(base/f"{a}_{s}.npz");m=read(base/f"{a}_{s}.json");keep=np.array([x["part"]=="unseen" for x in m["rows"]]);groups=np.array([x["task"] for x in m["rows"]])[keep]
                vv.append(z["optics"][keep]);rk.append(m["source_linear_rank"])
            vals[a]=np.mean(vv,0);ranks[a]=rk
        output["optics"]=pair(dict(columns=["1-tick physical RMS","same-time 1px RMS","CLS physical","CLS 1px","patch physical","patch 1px","physical angle deg","optical-twin trajectory angle deg","hand mm/tick"],source_effective_ranks=ranks),vals,groups,"original")
    physical=native(r/"servo",r/"servo",["original","attention","attention_physical","displacement","observer","hold","replay"])
    if physical:output["native_servo"]=physical
    mat=r/"material"
    if (mat/"audit/complete.json").exists():
        vals={}
        for part in ["calibration","newlayout","newtask"]:
            for mode in ["true_proposal","wrong_direction","no_proposal","wrong_time"]:
                v={}
                for m in ["frozen","fixed_address","image_transport","measured_transport"]:
                    entries=[]
                    for s in SEEDS:
                        zz=mat/"audit"/f"{m}_{s}";d=read(zz.with_suffix(".json")); groups=[];a=[]
                        with np.load(zz.with_suffix(".npz")) as f:
                            for k,info in d["native"][part].items():
                                y=f[k+"_"+mode];dt=f[k+"_dt"];moving=f[k+"_n_moving"];sel=(dt==8)&(moving>0)
                                if not sel.any():continue
                                g=y[sel].mean(0);groups.append(info["task"]);a.append([g[0],g[1],g[2],1-g[3]/max(g[4],1e-8),g[7],g[8]])
                        entries.append(a)
                    v[m]=np.mean(entries,0)
                vals[part+"_"+mode]=pair(dict(columns=["moving-region EPE px","zero-field EPE px","static EPE px","forecast moving-region R2 vs unchanged","inverse hand mm","inverse jaw mm"]),v,groups,"frozen")
        output["material"]=vals
    if (mat/"native/source_lock_11.json").exists():
        n=native(mat/"native",mat/"native",["original_tail","fixed_address","selected_transport","hold","replay"])
        if n:output["native_visual_tail"]=n
    world=r/"world"
    if (world/"source_lock_11.json").exists():
        modes=read(world/"protocol.json")["test_arms"];n=native(world,world,modes)
        if n:output["world_planning"]=n
        f=world/"independent_forks.npz"
        if f.exists() and control.exists():
            raw=np.load(control);keys=raw["key"][raw["groups"]=="test"];groups=["/".join(k.split("_")[-3:-1]) for k in keys]
            z=np.load(f);scores={}
            for h in (4,8):
                variants={};truth=z["truth"+str(h)]
                for a in modes:
                    if a in ("hold","replay"):continue
                    dec=z[a+str(h)+"_choices"];chosen=truth[np.arange(len(dec))[:,None],dec]
                    variants[a]=np.stack([(dec==np.arange(7)).mean(1),np.linalg.norm((chosen-truth)*[1,1,1,.5],axis=-1).mean(1)],1)
                scores[str(h)]=pair(dict(columns=["choice matches actual goal command","true one-step joint regret mm"]),variants,groups,"displacement_mean")
            output["world_forks"]=scores
    rep=r/"servo/replication_protocol.json"
    if rep.exists():
        plan=read(rep);byseed={};bycase=[]
        for s in SEEDS:
            values={}
            n=native(r/"servo",r/"servo",["original",*plan["test_arms"]],lane=f"native_{s}",custom_spec=plan,locations={"original":r/"servo/native_11"},case_values=values)
            if n:
                byseed[str(s)]=n
                bycase.append(values)
        if len(byseed)==3:
            output["native_replication"]=byseed
            groups=[c["suite"]+"/"+str(c["task"]) for c in plan["cases"] for _ in c["goals"]]
            values={a:np.mean([v[a] for v in bycase],axis=0) for a in bycase[0]}
            output["native_replication_pooled"]=pair(dict(columns=byseed["11"]["columns"],seeds=SEEDS),values,groups,"original")
    force=mat/"forced_field"
    if (force/"source_lock_11.json").exists():
        n=native(mat/"native",mat/"native",["original_tail","fixed_address","selected_transport","supervised_field","hold","replay"],locations={"supervised_field":force/"native_11"})
        if n:output["native_visual_tail_with_measured"]=n
    product=r/"product"
    if (product/"complete.json").exists():
        d=read(product/"complete.json");z=np.load(product/"independent_outcomes.npz");groups=[c["suite"]+"/"+str(c["task"]) for c in d["cases"]];new={}
        for h in (4,8):
            for mode in ("clean","shifted","no_commands","known_command","held_image_known"):
                vals={a:np.mean([z[f"{a}_{s}_{h}_{mode}"] for s in SEEDS],axis=0) for a in ["static","literal","ordinary","innovation"]}
                new[str(h)+"_"+mode]=pair(dict(columns=d["metrics"]),vals,groups,"static")
        output["product"]=new
    source=read(r/"source_lock.json");output["source_counts"]={k:len(v) for k,v in source["train"].items()}
    output["quality"]=dict(tasks_unseen=10,method="Intervals resample whole instruction IDs, averaging paired observations and then training seeds within an instruction. Fixed learned controls, named benchmark instructions; interpret sparse task counts explicitly.")
    from supplement import extra
    output.update(extra(r,pair,summary,native))
    return output
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();dst=a.root/"analysis.json";dump(dst,audit(a.root));print(dst)
