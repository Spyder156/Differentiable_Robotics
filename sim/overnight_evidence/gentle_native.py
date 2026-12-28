"""Re-run the registered acquired/retained contrast with bounded forces in actual native physics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from collect import Physical, R, digest, get_env, pack


def simulate(row, s, cfg, dest):
    c=s["targets"][row["target_idx"]]
    with np.load(R/"sources"/(row["case"]+".npz")) as f: commands=f["action"]
    env,o,instruction=get_env(s["suite"],s["task"],row["init"])
    try:
        p=Physical(env,c["object"]); o=p.settle(np.zeros(2))
        start_obs=pack(o); initial=digest(env.get_sim_state(),p.d.qacc_warmstart,p.d.ctrl,*start_obs)
        begin=max(0,c["grasp"]-36); end=min(len(commands),max(c["up"]+40,c["grasp"]+50))
        names=("rgb","wrist","q","truth_positions","truth_touch","truth_grasp","truth_clauses")
        record={k:[] for k in names}; ticks=[]; done=False
        mode=cfg["family"]; onset=row["retention_onset"]; finish=row["retention_tick"]
        angle=(row["seed"]%360)*np.pi/180
        direction=np.asarray([np.cos(angle),np.sin(angle)])
        for t in range(end+1):
            if t>=begin or done:
                vals=(*pack(o),*p.read(t))
                for k,x in zip(names,vals): record[k].append(x)
                ticks.append(t)
            if t==end or done:break
            p.m.geom_friction[p.friction_ids]=p.friction
            p.d.xfrc_applied[p.body]=0.
            a = mode=="grip" and c["close"]-1<=t<c["decision"]+3
            b = mode=="retention" and onset<=t<finish
            if a or b:
                p.m.geom_friction[p.friction_ids,0]=np.minimum(p.friction[:,0],cfg["mu"])
            if b and t<onset+5:p.d.xfrc_applied[p.body,2]=-p.mass*cfg["down"]
            if b and t<onset+2:p.d.xfrc_applied[p.body,:2]=p.mass*cfg["lateral"]*direction
            o,_,done,_=env.step(commands[t].astype(float).tolist())
        a,b=ticks[0],ticks[-1]
        dest.parent.mkdir(parents=True,exist_ok=True); tmp=dest.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**record,**row,language=instruction,actions=commands[a:b],previous=commands[a-1] if a else np.zeros(7,np.float32),
               ticks=ticks,start=initial,at_start=digest(*start_obs),command_hash=digest(commands[:b]),ref_close=c["close"],ref_grasp=c["grasp"],ref_lift=c["up"],
               truth_z0=p.z0,truth_objects=np.asarray(p.names),truth_target=p.index,truth_clause_names=json.dumps(p.goal),truth_terminal=done)
        tmp.replace(dest)
    finally:env.close()


def main():
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("source","test"));ap.add_argument("shard",type=int);ap.add_argument("shards",type=int);a=ap.parse_args()
    g=R/"gentle"; proto=json.loads((g/"protocol.json").read_text()); original=json.loads((R/"protocol.json").read_text())
    sources={s["key"]:s for s in original["sources"]}; cfg=proto["configs"].copy()
    if a.stage=="test":
        sel=json.loads((g/"selection.json").read_text())
        assert sel["protocol_sha256"]==hashlib.sha256((g/"protocol.json").read_bytes()).hexdigest()
        for family,mode in sel["chosen"].items():cfg[family+"_selected"]=cfg[mode]
    roster=g/("calibration.jsonl" if a.stage=="source" else "manifest.jsonl")
    rows=[json.loads(x) for x in roster.read_text().splitlines()]
    if a.stage=="source":
        mine=[r for r in rows if int(hashlib.sha256(r["group"].encode()).hexdigest()[:8],16)%a.shards==a.shard]
    else:
        groups=sorted({r["group"] for r in rows},key=lambda g:hashlib.sha256(g.encode()).digest())
        assigned=set(groups[a.shard::a.shards]);mine=[r for r in rows if r["group"] in assigned]
    for i,r in enumerate(mine):
        dest=g/"data"/r["split"]/(r["id"]+".npz")
        if not dest.exists():simulate(r,sources[r["case"]],cfg[r["mode"]],dest)
        if i%10==0:print(a.stage,a.shard,i+1,len(mine),flush=True)
    print("COMPLETE",a.stage,a.shard,len(mine),flush=True)
if __name__=="__main__":main()
