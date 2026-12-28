"""Measure matched outcome recognition, retrospective revisions and causal sensory substitutions."""
from pathlib import Path
import argparse,collections,json,time
import numpy as np
import torch
from bank import Bank,R
from observer import Observer
from train import score,savejson,digest
from sklearn.metrics import roc_auc_score,balanced_accuracy_score

EVENTS={"preclose":("ref_close",-4),"close":("ref_close",0),"grasp":("ref_grasp",0),"grasp4":("ref_grasp",4),"lift":("ref_lift",0),
        "decision":("decision",0),"later":("decision",12)}
MODS=["normal","zero_camera","shuffle_images","blind_swap","swap_wrist","swap_ext","reverse_camera","freeze_camera","shuffle_goal"]
BASELINES=["causal_all","prefix_all","last_all","causal_vision","prefix_vision","prefix_state"]
def auc(y,s):
    return float(roc_auc_score(y,s)) if len(set(np.asarray(y).tolist()))>1 else None

def balanced_targets(bank):
    pairs=[]
    for ids in bank.groups.values():
        base=next((i for i in ids if bank.rows[i]["mode"]=="nominal"),None)
        if base is None:continue
        for i in ids:
            if i!=base:pairs.append([base,i])
    return np.asarray(pairs,int)

def compare(bank,ii,yy,sc,endidx=None):
    a,b=ii.T;ok=yy[a]!=yy[b];a=a[ok];b=b[ok]
    if not len(a):return dict(discordant_pairs=0,concordance=None,cluster95=None,groups=0)
    sign=(sc[a]-sc[b])*(yy[a]-yy[b]);w=np.where(sign>1e-6,1.,np.where(sign< -1e-6,0.,.5))
    kk=np.array([bank.rows[i]["task_name"] for i in b]);by={k:float(np.mean(w[kk==k])) for k in np.unique(kk)}
    # Each task is a cluster; the main point estimate weights pairs, and this interval resamples complete tasks with all their pairs.
    rng=np.random.default_rng(288);keys=sorted(by);num=np.array([w[kk==k].sum() for k in keys]);den=np.array([(kk==k).sum() for k in keys]);z=rng.integers(len(keys),size=(3500,len(keys)))
    boot=num[z].sum(1)/den[z].sum(1)
    return dict(discordant_pairs=len(w),groups=len(set(bank.rows[i]["group"] for i in b)),concordance=float(w.mean()),cluster95=np.quantile(boot,[.025,.975]).tolist(),tasks=by)

def by_mechanism(bank,label,sc,ee):
    pair=balanced_targets(bank);out={};idx=bank.time(np.arange(bank.N),"decision")
    q=bank.data["q"].cpu().numpy()[np.arange(bank.N),idx]
    for name,ii in [("all_nominal_changes",pair),("invisible_contact",pair[[bank.rows[j]["mode"] in ("slick","slip") for _,j in pair]]),
                    ("initial_offset",pair[[bank.rows[j]["mode"].startswith("offset") for _,j in pair]])]:
        out[name]=compare(bank,ii,label,sc)
    a,b=pair.T
    near=(np.linalg.norm(q[a,:3]-q[b,:3],axis=-1)<.005)&(np.max(abs(q[a,6:]-q[b,6:]),axis=-1)<.001)
    out["same_gripper_scene_5mm_1mm"]=compare(bank,pair[near],label,sc) if near.any() else dict(discordant_pairs=0,concordance=None)
    for m in ("offset_near","offset_far","slick","slip"):
        ii=pair[[bank.rows[j]["mode"]==m for _,j in pair]]
        out[m]=compare(bank,ii,label,sc)
    return out

@torch.inference_mode()
def cf_query(model,bank):
    ids=[];query=[]
    # Only objects named as target in a real demonstrated phase of the same underlying source tape, never arbitrary added negatives.
    p=json.loads((R/"protocol.json").read_text());src={s["key"]:s for s in p["sources"]}
    for i,r in enumerate(bank.rows):
        ns=[v["object"] for v in src[r["case"]]["targets"]];goal=bank.objects[i][bank.targets[i]]
        for n in ns:
            if n!=goal and n in bank.objects[i]:ids.append(i);query.append(bank.objects[i].index(n))
    if not ids:return dict(n=0)
    s=[];y=[]
    for beg in range(0,len(ids),64):
        ix=np.array(ids[beg:beg+64]);e=bank.time(ix,"decision");args,labels=bank.batch(ix,e,query[beg:beg+64])
        with torch.autocast("cuda",torch.bfloat16):pred,_=model(*args)
        s.extend(pred[:,0].float().sigmoid().cpu().numpy());y.extend(labels[:,0].cpu().numpy())
    true=score(model,bank);a=np.array(ids);yt=true["labels"][a,0];st=true["score"][a];y=np.array(y);s=np.array(s);d=yt-y
    cut=d!=0;win=(st-s)*d
    return dict(n=len(a),informative=int(cut.sum()),actual_named_target_preference=float(np.mean(np.where(win[cut]>1e-6,1.,np.where(win[cut]<-1e-6,0.,.5)))) if cut.any() else None,
                true_goal_mean=float(st.mean()),alternate_goal_mean=float(s.mean()),alternate_positive=int(y.sum()))

@torch.inference_mode()
def padding_check(model,bank):
    ix=np.arange(min(12,bank.N));end=bank.time(ix,"ref_close",1);args,_=bank.batch(ix,end)
    z,q,a,l,n,e,anc=args
    with torch.autocast("cuda",enabled=False):
        u=model(*args,keep=True)
        def pad(t):return torch.cat([t,torch.randn_like(t[:,:min(7,t.shape[1])])*3],1)
        v=model(pad(z),pad(q),pad(a),l,n,e,anc,keep=True)
    return max(float((i-j).abs().max()) for i,j in zip(u,v))

def one(ck,bank,split):
    c=torch.load(ck,weights_only=True,map_location="cpu");m=c["mode"];net=Observer(m).cuda();net.load_state_dict(c["state"]);net.eval()
    out=R/"scores"/split/ck.stem;out.mkdir(exist_ok=True,parents=True)
    if (out/"summary.json").is_file():return
    rec={};arrays={};hidden={};old={};intended=bank.outcomes[np.arange(bank.N),bank.targets].astype(float);pair=balanced_targets(bank)
    for n,(ev,off) in EVENTS.items():
        d=score(net,bank,ev,off,all_arrays=(m in BASELINES))
        y=d["labels"][:,0].astype(float);s=d["score"];o=d["old_score"]
        rec[n]=dict(n=bank.N,positives=int(y.sum()),auc=auc(y,s),retrospective_auc=auc(y,o),grasp_auc=auc(d["labels"][:,1],d["now_score"][:,0]),
                    current_lift_auc=auc(d["labels"][:,2],d["now_score"][:,1]),observed_loss_auc=auc(d["labels"][:,3],d["now_score"][:,2]),observed_loss_positive=int(d["labels"][:,3].sum()),brier=float(np.mean((s-y)**2)),paired=compare(bank,pair,y,s),earlier_paired=compare(bank,pair,y,o))
        arrays[n]=s;arrays[n+"_past"]=o;arrays[n+"_state"]=d["now_score"];arrays[n+"_y"]=d["labels"]
        if m in BASELINES:hidden[n]=d["last"].astype(np.float16);old[n]=d["old"].astype(np.float16)
    main=by_mechanism(bank,intended,arrays["decision"],None);inter={}
    if c["seed"]==11 and m in BASELINES:
        for v in MODS[1:]:
            x=score(net,bank,intervention=v);sc=x["score"];arrays["intervention_"+v]=sc
            inter[v]=dict(auc=auc(intended,sc),mean_abs_score_change=float(np.mean(np.abs(sc-arrays["decision"]))),pair=compare(bank,pair,intended,sc))
    def spread(x):
        a=x.astype(float);a-=a.mean(0,keepdims=True);v=np.linalg.eigvalsh(a.T@a);v=np.maximum(v,0);return float(v.sum()**2/max(1e-20,np.sum(v*v)))
    mechanisms={}
    if m in BASELINES:
        anchor=old["close"].astype(float);later=old["decision"].astype(float)
        underlying=hidden["decision"].astype(float);delta=later-anchor
        mechanisms=dict(width=underlying.shape[1],median_full_revision_l2=float(np.median(np.linalg.norm(delta,axis=1))),
                  max_full_revision_l2=float(np.linalg.norm(delta,axis=1).max()),old_effective_rank=spread(later),latest_effective_rank=spread(underlying),
                  revision_effective_rank=spread(delta),old_probability_change=float(np.mean(np.abs(arrays["decision_past"]-arrays["close_past"]))))
        if c["seed"]==11:
            with (out/"states.npz").open("wb") as f:np.savez_compressed(f,**{k+"_last":u for k,u in hidden.items()},**{k+"_past":u for k,u in old.items()})
    with (out/"scores.npz").open("wb") as f:np.savez_compressed(f,ids=np.array([u['id'] for u in bank.rows]),**arrays)
    leakage=padding_check(net,bank)
    assert leakage<.002,(m,leakage)
    savejson(out/"summary.json",dict(mode=m,seed=c["seed"],split=split,weights_sha256=digest(ck),threshold=c["threshold"],call50=c["call50"],
              events=rec,at_decision=main,sensor_interventions=inter,full_dimensional=mechanisms,
              same_episode_alternative_query=cf_query(net,bank),future_padding_max_abs=leakage))
    print("SCORE",split,m,c["seed"],main["all_nominal_changes"]["concordance"],flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument("--split",choices=("newtask","newlayout","validation"));a.add_argument("--watch",action="store_true");x=a.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    splits=[x.split] if x.split else ["newtask","newlayout","validation"];banks={k:Bank(k,"cuda") for k in splits}
    counts=json.loads((R/"protocol.json").read_text())["counts"];assert all(b.N==counts[k] for k,b in banks.items())
    while True:
        for ck in sorted((R/"models").glob("*.pt")):
            if ck.with_suffix(".json").exists():
                for sk,b in banks.items():one(ck,b,sk)
        if not x.watch:break
        if (R/"heads.complete").exists():
            sealed=list((R/"models").glob("*.json"))
            if len(sealed)==39 and all((R/"scores"/sk/ck.stem/"summary.json").is_file() for ck in sealed for sk in splits):break
        time.sleep(15)
    if len(splits)==3 and all(len(list((R/"scores"/sk).glob("*/summary.json")))==39 for sk in splits):
        (R/"scores.complete").write_text(str(time.time()))
if __name__=="__main__":main()
