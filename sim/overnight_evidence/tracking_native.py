"""Independent native evaluation of causal reference memory at a shared reacquisition opportunity."""
import argparse
from contextlib import closing
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from collect import R,Physical,get_env,shift,pack,digest
from recovery_native import Recovery,S,HORIZON,write
from tracking_policy import VisualTracker,match,observation,select

D=R/"tracking"
def one(row,meta,c,ref,stage,arm,out,ref_xy=None,tracker=None,expected=None):
    e,o,instruction=get_env(meta["suite"],meta["task"],row["init"])
    try:
        physical=Physical(e,meta["object"]);o=physical.settle(shift(row));im,wr,q=pack(o)
        sd=digest(e.get_sim_state(),physical.d.qacc_warmstart,physical.d.ctrl,im,wr,q)
        source=Recovery(ref);go=c["decision"];beg=max(0,c["grasp"]-36);dest=HORIZON[meta["suite"]];prev=np.zeros(7,np.float32);ac=ref["action"]
        imgs=[];wrist=[];states=[];startq=[];clock=[];previous=[];matches=[];compare=hashlib.sha256();fork=None
        live_score=None;run=arm;retry=arm!="carry";done=False
        qlog=[];actions=[];xyz=[];gt=[];touch=[];clauses=[];frames=[];film=[];wfilm=[]
        hist=None;target_xy=None;which=None;delta=None;point=None
        for t in range(dest+1):
            im,wr,q=pack(o)
            if t in (0,go) or (t==go+8 and retry):
                matches.append(match(source.src,im));startq.append(q.copy())
            if beg<=t<=go:
                for a in (im,wr,q,prev):compare.update(np.ascontiguousarray(a).tobytes())
                imgs.append(im);wrist.append(wr);states.append(q);clock.append(t);previous.append(prev)
            if t==go:
                fork=compare.hexdigest()
                if expected is not None:assert (sd,fork)==(expected["initial"],expected["fork"])
                if run=="live":
                    safe=dict(rgb=np.array(imgs),wrist=np.array(wrist),q=np.array(states),prev=np.array(previous),ticks=np.array(clock),
                            instruction=instruction,target=meta["object"],close=c["close"],decision=go)
                    with Client(("127.0.0.1",22597),authkey=b"paired-native-evidence") as conn:
                        conn.send(safe);live_score=conn.recv()
                    retry=bool(live_score["retry"])
            if t==go+8 and retry:
                feats,candidates=observation(matches,startq);hist=feats
                point=digest(im,wr,q)
                if expected is not None:assert expected["reobserve"]==point
                if stage=="fit":
                    target_xy=physical.positions()[physical.index,:2]-ref_xy
                    write(out,dict(**row,matches=matches,states=startq,features=feats,candidates=candidates,truth_xy=target_xy,eligible=True,initial=sd,fork=fork,reobserve=point));return
                if stage=="prefix":
                    write(out,dict(**row,matches=matches,states=startq,features=feats,candidates=candidates,eligible=True,decision_available=True,initial=sd,fork=fork,reobserve=point,
                        rgb=imgs,wrist=wrist,q=states,prev=previous,ticks=clock,instruction=instruction,target=meta["object"],source_close=c["close"],decision=go));return
                delta,which=select("learned" if run=="live" else run,matches,startq,tracker)
                source.delta=delta
            if stage not in ("fit","prefix"):
                pos,ct,g,p=physical.read(t);xyz.append(pos);touch.append(ct);gt.append(g);clauses.append(p);qlog.append(q)
                if t%8==0 or done or t==dest:
                    frames.append(t);film.append(im[::2,::2]);wfilm.append(wr[::2,::2])
            if done or t==dest:break
            if retry and t>=go:u=source.action(t-go,im,q)
            elif t<len(ac):u=ac[t]
            else:u=np.r_[np.zeros(6),ac[-1,6]].astype(np.float32)
            actions.append(u.copy());physical.force(row,t,c);o,_,done,_=e.step(u.astype(float).tolist());prev=u.copy()
        if stage in ("fit","prefix"):
            # An official success can end a trajectory before the next registered query. Preserve it without inventing sensor/target observations.
            assert done and t<go+8,(row["id"],t,go)
            write(out,dict(**row,eligible=False,decision_available=t>=go,initial=sd,fork=fork or "",reobserve="",
                   rgb=imgs,wrist=wrist,q=states,prev=previous,ticks=clock,instruction=instruction,target=meta["object"],
                   source_close=c["close"],decision=go,terminal_tick=t,terminal_goal=bool(done)))
            return
        write(out,dict(**row,initial=sd,fork=fork or "",go=go,reobserve=point or "",terminal_tick=t,started=go if retry and t>go else -1,
            goal=bool(done),arm=arm,online_score=json.dumps(live_score),delta=np.asarray(delta if delta is not None else [0,0,0]),
            weights=np.asarray(which if which is not None else [0,0,0]),rgb=film,wrist=wfilm,frames=frames,q=qlog,actions=actions,
            truth_target=physical.index,truth_z0=physical.z0,truth_positions=np.asarray(xyz,np.float32),truth_objects=physical.names,
            truth_touch=touch,truth_grasp=gt,truth_clauses=clauses,truth_clause_names=json.dumps(physical.goal)))
    finally:e.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--stage",choices=["fit","prefix","paths","live"],required=True);p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1);a=p.parse_args()
    proto=json.loads((D/"protocol.json").read_text());srcs={s["key"]:s for s in json.loads((R/"protocol.json").read_text())["sources"]}
    origins=json.loads((D/"training_only_origins.json").read_text()) if a.stage=="fit" else None
    tracker=None
    if a.stage in ("paths","live"):
        assert (D/"decision_lock.json").exists()
        with np.load(D/"tracker.npz") as f:tracker=VisualTracker(f)
    rows=[json.loads(v) for v in (D/"manifest.jsonl").read_text().splitlines()]
    for i,row in enumerate(rows):
        if i%a.shards!=a.shard or (row["split"]=="test")!=(a.stage!="fit"):continue
        if a.stage=="live" and not (row["init"]==43 and row["mode"] in ("nominal","offset_far","slip")):continue
        name=row["task_name"];meta=proto["tasks"][name];c=srcs[row["case"]]["targets"][row["target_idx"]]
        with np.load(S/"refs"/(name+".npz")) as f:ref={k:f[k] for k in f.files}
        expected=None
        if a.stage in ("paths","live"):
            with np.load(D/"prefix/test"/(row["id"]+".npz")) as f:expected={k:str(f[k]) for k in ("initial","fork","reobserve")}
        for arm in (proto["actions"] if a.stage=="paths" else [a.stage]):
            outfile=D/a.stage/row["split"]/(row["id"]+("_"+arm if a.stage in ("live","paths") else "")+".npz")
            if not outfile.is_file():one(row,meta,c,ref,a.stage,arm,outfile,np.array(origins[name]) if origins is not None else None,tracker,expected)
        print(a.stage,row["id"],flush=True)
if __name__=="__main__":main()
