"""Count genuine physical perturbation outcomes without substituting action sign for acquisition evidence."""
import argparse,collections,hashlib,json,os
from pathlib import Path
import numpy as np
from train import savejson
from bank import R

def main(partial=False):
    rows=[json.loads(s) for s in (R/"manifest.jsonl").read_text().splitlines()];groups=collections.defaultdict(list)
    for r in rows:groups[r["group"]].append(r)
    cases=[];pairs=[];summary={};hidden=[];store=R/"physics_inventory";store.mkdir(exist_ok=True)
    for g,gg in groups.items():
        out=store/(g+".json")
        if out.exists():doc=json.loads(out.read_text())
        else:
            paths=[R/"data"/r["split"]/(r["id"]+".npz") for r in gg]
            if not all(p.exists() for p in paths):
                if partial:continue
                raise ValueError(g)
            ref=gg.index(next(r for r in gg if r["mode"]=="nominal"));data=[]
            for r,p in zip(gg,paths):
                with np.load(p) as f:
                    a={k:f[k] for k in ("q","actions","ticks","truth_grasp","truth_touch","truth_positions","truth_z0","truth_clauses","truth_target","truth_objects","truth_terminal","ref_grasp","ref_close","decision","start","command_hash")}
                    t=a["ticks"];on=int(a["ref_close"])-1 if r["mode"]=="slick" else int(a["ref_grasp"])+3
                    upto=np.flatnonzero(t<=on)
                    for camera in ("rgb","wrist"):
                        im=f[camera];a[camera+"_tick_hash"]=[hashlib.blake2b(fr.tobytes(),digest_size=12).hexdigest() for fr in im]
                    data.append(a)
            base=data[ref];e=[];pys=[]
            for r,d in zip(gg,data):
                ix=int(d["truth_target"]);t=d["ticks"];g1=d["truth_grasp"][:,ix];ct=d["truth_touch"][:,ix].any(1);height=d["truth_positions"][:,ix,2]-d["truth_z0"][ix]
                h=g1&(height>=.025);st=np.zeros_like(h);st[2:]=h[:-2]&h[1:-1]&h[2:];within=(t>=int(d["ref_grasp"])-20)&(t<=int(d["decision"]));y=bool(st[within].any())
                ii=np.flatnonzero(st);loss=False
                if len(ii):
                    # A sustained loss while the command still asks for closure is a slip candidate, distinguished from voluntary release below.
                    previous=np.r_[0,d["actions"][:,6]]
                    for j in range(int(ii[0])+1,len(t)-2):
                        if not g1[j:j+3].any() and np.all(previous[j:j+3]>0):loss=True;break
                def first(a):return int(t[np.flatnonzero(a)[0]]) if a.any() else None
                e.append(dict(id=r["id"],group=r["group"],task=r["task_name"],split=r["split"],mode=r["mode"],object=str(d["truth_objects"][ix]),
                              touched=bool(ct.any()),grasped=bool(g1.any()),held_by_decision=y,sustained_held_ever=bool(st.any()),slip_candidate=bool(loss),
                              first_touch=first(ct),first_grasp=first(g1),first_stable=first(st),max_rise_mm=float(1000*height.max()),terminal=bool(d["truth_terminal"])))
                if r["mode"]=="nominal":continue
                comm,ib,ir=np.intersect1d(base["ticks"],t,return_indices=True)
                # Recorded action at t is outgoing from the observation, so intersect only actual controls.
                uu=(ib<len(base["actions"]))&(ir<len(d["actions"]));assert np.array_equal(base["actions"][ib[uu]],d["actions"][ir[uu]])
                tq=int(d["ref_close"])-1 if r["mode"]=="slick" else int(d["ref_grasp"])+3 if r["mode"]=="slip" else int(t[0])-1
                pre=comm<=tq;dif={}
                for k in ("rgb","wrist"):
                    aa=np.array(base[k+"_tick_hash"])[ib];bb=np.array(d[k+"_tick_hash"])[ir];changed=aa!=bb;at=np.flatnonzero(changed)
                    dif[k+"_prefork_equal"]=bool(not changed[pre].any()) if pre.any() else None;dif[k+"_first_divergence"]=int(comm[at[0]]) if len(at) else None
                dt=int(d["decision"]);nb=ib[np.argmin(abs(comm-dt))];nr=ir[np.argmin(abs(comm-dt))]
                pys.append(dict(group=r["group"],task=r["task_name"],split=r["split"],mode=r["mode"],id=r["id"],nominal_id=gg[ref]["id"],commands_equal=True,
                        n_shared=len(comm),reset_equal=bool(str(d["start"])==str(base["start"])),prefork_controls=int(pre.sum()),
                        arm_prefork_equal=bool(np.array_equal(base["q"][ib[pre]],d["q"][ir[pre]])) if pre.any() else None,
                        decision_wrist_delta_mm=float(1000*np.linalg.norm(base["q"][nb,:3]-d["q"][nr,:3])),decision_finger_delta_mm=float(1000*np.max(np.abs(base["q"][nb,6:]-d["q"][nr,6:]))),**dif))
            yy={v["id"]:v["held_by_decision"] for v in e}
            for q in pys:q['opposite']=bool(yy[q["id"]]!=yy[q["nominal_id"]]);q["nominal_held"]=yy[q["nominal_id"]];q["changed_held"]=yy[q["id"]]
            doc=dict(episodes=e,pairs=pys);savejson(out,doc)
        cases.extend(doc["episodes"]);pairs.extend(doc["pairs"])
    for sp in ("train","validation","newlayout","newtask","all"):
        for m in ("all","nominal","offset_near","offset_far","slick","slip"):
            rr=[v for v in cases if (sp=="all" or v["split"]==sp) and (m=="all" or v["mode"]==m)]
            pp=[v for v in pairs if (sp=="all" or v["split"]==sp) and (m=="all" or v["mode"]==m)]
            summary[sp+"/"+m]=dict(n=len(rr),held=sum(v["held_by_decision"] for v in rr),grasp=sum(v["grasped"] for v in rr),slip=sum(v["slip_candidate"] for v in rr),
              matched_nominal_pairs=len(pp),opposite=sum(v["opposite"] for v in pp),identical_starts=sum(v["reset_equal"] for v in pp),timed_preforks=sum(v["prefork_controls"]>0 for v in pp),
              rgb_preforks=sum(v["rgb_prefork_equal"]==True for v in pp),wrist_preforks=sum(v["wrist_prefork_equal"]==True for v in pp))
    if not partial:assert len(cases)==len(rows)
    savejson(R/("physics_partial.json" if partial else "physics_inventory.json"),dict(n=len(cases),summary=summary,episodes=cases,pairs=pairs))
    print("INVENTORY",len(cases),len(pairs),sum(q["opposite"] for q in pairs),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
