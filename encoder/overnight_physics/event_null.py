"""Separate advance notice of a command switch from merely observing it one control late."""
import argparse,json,time
from pathlib import Path
import numpy as np
from fit import TECHNIQUES,SEEDS
from streams import digest,write,wait
from event_timing import THRESHOLDS

WINDOWS={"exact":(0,0),"advance_two":(0,2),"symmetric_two":(-2,2)}
def signed_hits(prob,threshold):
    sign=prob.argmax(1)+1;active=np.where(prob.max(1)>=threshold,sign,0)
    rises=np.nonzero((active!=0)&(active!=np.r_[0,active[:-1]]))[0];last=[-10,-10,-10];d=np.zeros(len(active),"uint8")
    for t in rises:
        k=active[t]
        if t-last[k]>=3:d[t]=k;last[k]=t
    return d

def matches(detections,truth,lo,hi):
    out=np.zeros((2,3),int);used=set()
    det=np.nonzero(detections)[0];gt=np.nonzero(truth)[0]
    out[:,1]=np.bincount(detections[det],minlength=3)[1:];out[:,2]=np.bincount(truth[gt],minlength=3)[1:]
    for t in det:
        label=detections[t];available=[m for m in range(max(0,t+lo),min(len(truth),t+hi+1)) if truth[m]==label and m not in used]
        if available:
            best=min(available,key=lambda j:(abs(j-t),j));used.add(best);out[label-1,0]+=1
    return out

def fscore(all_stats):
    d=np.sum(all_stats,0);return float(np.mean(2*d[:,0]/np.maximum(1,d[:,1]+d[:,2])))
def unpack(z,part):
    ix=np.r_[0,z[part+"_lengths"].cumsum()];scores=z[part+"_score"].astype("float32");y=z[part+"_truth"]
    return [(scores[s:e],y[s:e]) for s,e in zip(ix[:-1],ix[1:])]
def ap_score(y,pr):
    metrics=[]
    for c in (1,2):
        gt=y==c;ix=np.argsort(-pr[:,c-1],kind="stable");a=gt[ix];metrics.append(float(((a.cumsum()/(1+np.arange(len(a))))*a).sum()/max(1,sum(a))))
    return metrics

def process(root):
    base=root/"results/event_timing";wait(base/"complete.json");out=root/"results/event_null";out.mkdir(exist_ok=True)
    for s in SEEDS:
        for a in TECHNIQUES:
            tag=f"{a}_{s}";dst=out/(tag+".npz")
            if dst.exists():continue
            z=np.load(base/(tag+".npz"));cs=unpack(z,"calibration");choose={}
            for name,(lo,hi) in WINDOWS.items():
                options=[]
                for t in THRESHOLDS:
                    st=[matches(signed_hits(p,t),y,lo,hi) for p,y in cs]
                    options.append(fscore(st))
                i=int(np.argmax(options));choose[name]=dict(thr=float(THRESHOLDS[i]),scores=options)
            write(out/(tag+".source.json"),dict(causal_thresholds=choose,source=digest(base/(tag+".source.json")),method="Exactly at t or 0–2 controls before the first occurrence of a signed switch. Calibration uses six whole source instructions and no held labels."))
            results={}
            for part in ("familiar","unseen"):
                rows=unpack(z,part);stats=[]
                for name,(lo,hi) in WINDOWS.items():
                    t=choose[name]["thr"];det=[];lag=[];null=[]
                    for i,(p,y) in enumerate(rows):
                        d=signed_hits(p,t);det.append(matches(d,y,lo,hi))
                        # In expert recordings, sign(y[t-1]) equals the observed previous command change
                        # at tick t, obtainable directly from the two previous applied commands.
                        past=np.r_[0,y[:-1]];lag.append(matches(past,y,lo,hi))
                        offset=np.random.default_rng(48107+i).integers(1,len(y),size=12)
                        null.append(np.mean([matches(np.roll(d,int(k)),y,lo,hi) for k in offset],0))
                    results[part+"_"+name+"_head"]=np.stack(det);results[part+"_"+name+"_observed_previous"]=np.stack(lag);results[part+"_"+name+"_phase_null"]=np.stack(null)
                ids=[e["task"] for e in json.loads((base/(tag+".json")).read_text())["rows"][part]]
                for task in sorted(set(ids)):
                    pair=[d for d,i in zip(rows,ids) if i==task];p=np.concatenate([v[0] for v in pair]);y=np.concatenate([v[1] for v in pair])
                    stats.append([task,*ap_score(y,p),np.mean(y==1),np.mean(y==2)])
                results[part+"_signed_ap"]=np.array(stats)
            np.savez_compressed(dst,**results);print("event advance null",tag,flush=True)
    write(out/"complete.json",dict(source=digest(base/"complete.json"),files={f"{a}_{s}":digest(out/f"{a}_{s}.npz") for s in SEEDS for a in TECHNIQUES},note="Post-primary diagnostic. Phase-matched nulls circularly shift the detector's own signed event sequence within each episode; they are reference distributions rather than deployable causal controllers. A never-switch persistence detector has zero event recall."))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();process(a.root)
