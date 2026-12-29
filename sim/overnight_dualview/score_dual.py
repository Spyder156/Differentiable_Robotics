"""Read back deployed actions, goals, target acquisition, and shared sensor history."""
import argparse
import json
from pathlib import Path
import numpy as np
from motor_design import ARMS,SEEDS,VIEWS,sha,write
from measure import one,paired,rates
from prefixes import compare


def score(root,arm,partial=False):
    base=root/"outputs"/arm
    plan=json.loads((root/"motor_protocol.json").read_text())
    rows=[];audits=[];fits={};weight_hashes={}
    for seed in SEEDS:
        paths={}
        for view in VIEWS:
            tag=f"{view}_{seed}";p=base/"models"/(tag+".pt");lock=base/"locks"/(tag+".json")
            if not lock.exists():
                if not partial:raise FileNotFoundError(lock)
                continue
            fit=json.loads(p.with_suffix(".json").read_text());policy=json.loads(lock.read_text());lh=sha(lock);wh=sha(p)
            assert fit["weights"]==wh==policy["checkpoint"] and policy["protocol"]==sha(root/"motor_protocol.json")
            fits[view,seed]=fit;weight_hashes[tag]=wh
            for case in plan["cases"]:
                suite,task,init=(case[k]for k in ("suite","task","init"))
                f=base/"native"/f"{suite}_t{task:02d}_i{init:02d}_{tag}.npz"
                if not f.exists():
                    if not partial:raise FileNotFoundError(f)
                    continue
                row=one(f)
                assert row["kind"]==view and row["seed"]==seed and row["weight"]==wh and row["lock"]==lh
                rows.append(row);paths.setdefault((suite,task,init),{})[view]=f
        if all((v,seed) in fits for v in VIEWS):
            a,b=(fits[v,seed] for v in VIEWS)
            assert all(a[k]==b[k]for k in ("initial_parameters","schedule","split_targets","steps","parameters","protocol"))
        for (suite,task,init),p in paths.items():
            if len(p)!=2:continue
            with np.load(p["repeat"])as a,np.load(p["dual"])as b:
                arrays=lambda f:{k:f[k]for k in ("a","q","img","start")}
                res=compare(arrays(a),arrays(b));n=min(int(a["steps"]),int(b["steps"]),res["identical_joint_commands"]+1)
                res["shared_prefix_wrist_equal"]=bool(np.array_equal(a["wrist_img"][:n],b["wrist_img"][:n]))
                res["initial_wrist_equal"]=bool(a["start"][2]==b["start"][2])
                aa=a["z"][:n].reshape(n,17,64);bb=b["z"][:n].reshape(n,17,64)
                assert np.array_equal(aa[:,:,:32],aa[:,:,32:])
                res["identical_front_embedding_on_common_photographs"]=bool(np.array_equal(aa[:,:,:32],bb[:,:,:32]))
                res["first_frame_wrist_vs_front_rms"]=float(np.sqrt(np.mean((bb[0,:,:32].astype("f")-bb[0,:,32:].astype("f"))**2)))
            audits.append(dict(suite=suite,task=task,init=init,seed=seed,**res))
    bad=[r for r in audits if not all(r[k]for k in ("start_equal","shared_prefix_wrist_equal","shared_prefix_q_equal",
                                                      "shared_prefix_front_equal","identical_front_embedding_on_common_photographs"))]
    flagged={(r["suite"],r["task"],r["init"],r["seed"])for r in bad};groups={}
    for key in ("all","familiar","unseen","spatial","object","goal","10"):
        sub=[r for r in rows if key=="all" or key in (r["suite"],r["exposure"])]
        clean=[r for r in sub if (r["suite"],r["task"],r["init"],r["seed"])not in flagged]
        groups[key]=dict(rates={v:rates([r for r in sub if r["kind"]==v])for v in VIEWS},
                         comparisons={m:dict(all=paired(sub,"repeat","dual",m,m!="success"),
                                             strict=paired(clean,"repeat","dual",m,m!="success"))for m in ("success","contact","grasp","lift")})
    result=dict(arm=arm,observed=len(rows),complete=len(rows)==480,matched_starts=len(audits),prefix_exceptions=bad,
                groups=groups,weights=weight_hashes,protocol=sha(root/"motor_protocol.json"))
    write(base/"scores.json",result);write(base/"rows.json",rows);write(base/"prefixes.json",audits)
    if not partial:
        assert len(rows)==480 and len(audits)==240
        (base/"complete").write_text("480 physical runs and 240 wrist interventions scored\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("arm",choices=ARMS);p.add_argument("--partial",action="store_true")
    a=p.parse_args();print(json.dumps({k:v for k,v in score(a.root,a.arm,a.partial).items()if k in ("arm","observed","matched_starts")}))
