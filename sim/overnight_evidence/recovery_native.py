"""Prospective native retries with ordinary measurements; labels are recorded privately after each applied command."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from collect import R,Physical,get_env,shift,pack,digest

S=R/"recovery";sys.path.insert(0,str(S))
from reference_matcher import estimate,weight

HORIZON={"10":520,"spatial":220,"object":280,"goal":300}
def write(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(".part")
    with tmp.open("wb") as f:np.savez_compressed(f,**obj)
    tmp.replace(p)
def target_time(c,arm):
    return max(0,c["close"]+3) if arm=="early" else c["decision"] if arm=="decision" else c["decision"]+12
def policy_inputs(ref):
    # Use matching-resolution appearance in both photographs; no target position is present on an evaluation episode.
    d=dict(ref);d["img"]=np.array(Image.fromarray(ref["img"]).resize((128,128),Image.Resampling.BICUBIC).resize((256,256),Image.Resampling.BICUBIC));return d

class Recovery:
    def __init__(self,ref):
        self.r=ref;self.src=policy_inputs(ref);self.j=max(0,int(ref["grasp"])-24);self.delta=None
    def action(self,age,im,q):
        if age<8:return np.array([0,0,.85,0,0,0,-1],np.float32)
        if self.delta is None:
            img=np.asarray(Image.fromarray(im).resize((256,256),Image.Resampling.BICUBIC))
            self.delta=estimate(self.src,img,(True,False))["delta"]
        ref=self.r;d=self.delta
        if age<32:
            i=self.j;target=ref["q"][i,:3]+weight(i,ref)*d+np.array([0,0,.035*max(0,1-(age-8)/14)])
            angular=(Rotation.from_rotvec(ref["q"][i,3:6])*Rotation.from_rotvec(q[3:6]).inv()).as_rotvec()
            return np.r_[np.clip(14*(target-q[:3]),-1,1),np.clip(2*angular,-1,1),-1.].astype(np.float32)
        i=self.j+age-32
        if i>=len(ref["action"]):return np.r_[np.zeros(6),ref["action"][-1,6]].astype(np.float32)
        w=weight(i,ref);wn=weight(i+1,ref);u=ref["action"][i].copy();target=ref["q"][i,:3]+w*d
        u[:3]=np.clip(u[:3]+14*(target-q[:3])+(wn-w)*d/.05,-1,1)
        e=(Rotation.from_rotvec(ref["q"][i,3:6])*Rotation.from_rotvec(q[3:6]).inv()).as_rotvec();u[3:6]=np.clip(u[3:6]+2*e,-1,1);return u

def trajectory(row,meta,ref,c,arm,out,expected=None,online=None):
    """online receives only RGB, proprioception, applied control history and the source task query at the common decision."""
    e,o,instruction=get_env(meta["suite"],meta["task"],row["init"]);phy=Physical(e,meta["object"]);vec=shift(row)
    try:
        o=phy.settle(vec);im,w,q=pack(o);start=digest(e.get_sim_state(),phy.d.qacc_warmstart,phy.d.ctrl,im,w,q)
        ac=ref["action"];begin=max(0,c["grasp"]-36);last=target_time(c,"late");dest=HORIZON[meta["suite"]]
        record_only=arm=="prefix";base=arm;go=target_time(c,arm) if arm in ("early","decision","late") else None
        ims=[];wrs=[];qs=[];ts=[];prevs=[];frames=[];film=[];wfilm=[];after=[];all_q=[];us=[];gt=[];pos=[];touch=[];clauses=[];done=False
        prefix_hash={};seen=hashlib.sha256();online_score=None;rc=Recovery(ref);prev=np.zeros(7,np.float32);started=None
        for t in range(dest+1):
            im,w,q=pack(o)
            if begin<=t<=last:
                for a in (im,w,q,prev):seen.update(np.ascontiguousarray(a).tobytes())
                ims.append(im);wrs.append(w);qs.append(q);ts.append(t);prevs.append(prev.copy())
                if t in [target_time(c,a) for a in ("early","decision","late")]:
                    prefix_hash[str(t)]=seen.hexdigest()
                    if expected is not None and (go is None or t<=go):assert prefix_hash[str(t)]==expected[str(t)],(row["id"],arm,t)
            if record_only:
                if t>=last or done:break
            else:
                coords,ct,gr,pred=phy.read(t);gt.append(gr);pos.append(coords);touch.append(ct);clauses.append(pred);all_q.append(q)
                if t%8==0 or done or t==dest:frames.append(t);film.append(im[::2,::2].copy());wfilm.append(w[::2,::2].copy())
                if done or t==dest:break
            if online is not None and t==c["decision"]:
                safe=dict(rgb=np.array(ims),wrist=np.array(wrs),q=np.array(qs),prev=np.array(prevs),ticks=np.array(ts),instruction=instruction,
                                target=meta["object"],grasp=c["grasp"],close=c["close"],decision=c["decision"])
                online_score=online(safe);go=t if online_score["retry"] else None
            if go is not None and t>=go:
                u=rc.action(t-go,im,q)
                if started is None:started=t
            elif t<len(ac):u=ac[t]
            else:u=np.r_[np.zeros(6),ac[-1,6]].astype(np.float32)
            us.append(u.copy());phy.force(row,t,c);o,_,done,_=e.step(u.astype(float).tolist());prev=u
        if record_only:
            write(out,dict(rgb=ims,wrist=wrs,q=qs,prev=prevs,ticks=ts,source_grasp=c['grasp'],source_close=c['close'],source_lift=c['up'],decision=c['decision'],
                initial=start,prefix_hash=json.dumps(prefix_hash,sort_keys=True),instruction=instruction,target=meta["object"],**row));return
        result=dict(rgb=film,wrist=wfilm,frames=frames,q=all_q,actions=us,truth_positions=np.asarray(pos,np.float32),truth_z0=phy.z0,truth_touch=touch,truth_grasp=gt,truth_clauses=clauses,
                    truth_objects=phy.names,truth_target=phy.index,truth_clause_names=json.dumps(phy.goal),goal=bool(done),
                    initial=start,prefix_hash=json.dumps(prefix_hash,sort_keys=True),branch=base,started=-1 if started is None else started,terminal_tick=t,
                    correction_xy=np.full(3,np.nan) if rc.delta is None else rc.delta,online_score=json.dumps(online_score),**row)
        write(out,result)
    finally:e.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--split",choices=["cal","test"],required=True);p.add_argument("--stage",choices=["prefix","branches","live"],required=True)
    p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1);a=p.parse_args()
    doc=json.loads((S/"protocol.json").read_text());base=json.loads((R/"protocol.json").read_text());lookup={x["key"]:x for x in base["sources"]}
    rows=[json.loads(t) for t in (S/"manifest.jsonl").read_text().splitlines()]
    if a.stage=="branches" and a.split=="test":assert (S/"decision_lock.json").is_file()
    live=None
    if a.stage=="live":
        from multiprocessing.connection import Client
        def live(s):
            with Client(("127.0.0.1",22596),authkey=b"paired-native-evidence") as conn:
                conn.send(s);return conn.recv()
        assert (S/"decision_lock.json").is_file()
    for i,row in enumerate(rows):
        if row["split"]!=a.split or i%a.shards!=a.shard:continue
        if a.stage=="live" and not (row["init"]==38 and row["mode"] in ("nominal","offset_far","slip")):continue
        meta=doc["tasks"][row["task_name"]];case=lookup[row["case"]];c=case["targets"][row["target_idx"]]
        with np.load(S/"refs"/(row["task_name"]+".npz")) as f:ref={k:f[k] for k in f.files}
        refpath=S/"prefix"/row["split"]/(row["id"]+".npz")
        if a.stage=="prefix":
            if not refpath.exists():trajectory(row,meta,ref,c,"prefix",refpath)
        else:
            with np.load(refpath) as f:expected=json.loads(str(f["prefix_hash"]))
            for arm in (("live",) if a.stage=="live" else doc["native_branches"]):
                out=S/a.stage/row["split"]/(row["id"]+"_"+arm+".npz")
                if not out.exists():trajectory(row,meta,ref,c,arm,out,expected,live)
        print(a.stage,row["id"],flush=True)
    print("COMPLETE",a.stage,a.shard,flush=True)
if __name__=="__main__":main()
