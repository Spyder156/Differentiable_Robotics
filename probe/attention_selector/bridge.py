"""Convert signed native artifacts into an outcome-free sensor file or a separately released return table."""
import argparse
from pathlib import Path
import numpy as np

from data import read, FEATURES
from protocol import ARMS, BASE, OUT, save, sha

PARENT="a40e03a42c1d15a8f01e793cb19ad450fc0ad99827b672c62bc790dce5464027"

EXPECTED = {"fit":108,"validation":54,"test":88,"disturbed":66}


def source_paths(native, split):
    registry=native/"protocol.json"
    if split=="disturbed":
        manifest=read(native/"manifests/disturbed.json")["jobs"]
        roster=[row["case"] for row in manifest if row["arm"]=="carry"]
        registered=read(OUT/"disturbed/roster.json")
        assert all(any(all(r[k]==c[k] for k in ("id","task","suite","layout","fork","pulse")) for r in registered) for c in roster)
    else:
        roster=read(registry)["forks"][split]
    assert len(roster)==EXPECTED[split] and len({c["id"] for c in roster})==len(roster)
    return roster,native/"forks"/split,registry


def observe(native, dest, split):
    roster, folder, registry=source_paths(native,split)
    out=dest/split;out.mkdir(parents=True,exist_ok=True)
    records=[];enrolled=[];checks={}
    for c in roster:
        path=folder/"exposed"/(c["id"]+".npz");checks[c["id"]]=sha(path)
        with np.load(path,allow_pickle=False) as z:
            assert str(z["id"])==c["id"] and int(z["layout"])==c["layout"]
            assert str(z["model_sha"])==PARENT and str(z["protocol"])==sha(registry)
            reached=bool(z["reached"]);enrolled.append(dict(**c,reached=reached))
            if not reached:continue
            assert int(z["tick"])==c["fork"] and int(z["age"])==4
            assert np.array_equal(z["rgb9"][::2],z["rgb5"]) and np.array_equal(z["rgb5"][-3:],z["rgb"])
            row={k: z["held" if k=="plan" else k] for k in FEATURES}
            row.update(ids=c["id"],group=c["suite"]+"_"+str(c["task"]),suite=c["suite"],
                       layout=c["layout"],stratum=c["band"]);records.append(row)
    with (out/"observed.part").open("wb") as f:np.savez_compressed(f,**{k:np.stack([row[k] for row in records]) for k in records[0]})
    (out/"observed.part").replace(out/"observed.npz")
    save(out/"enrolled.json",enrolled,True)
    save(out/"sensor_lock.json",dict(enrolled=sha(out/"enrolled.json"),observed=sha(out/"observed.npz"),
        source_registry=sha(registry),all_exposed=checks,registered=len(roster),reached=len(records)),True)


def released(native,dest,split):
    roster,folder,registry=source_paths(native,split)
    if split in ("test","disturbed"):
        lock=read(dest/split/"decision_lock.json")
        assert sha(dest/split/"decisions.json")==lock["sha256"]
        assert sha(dest/"models/weights_lock.json")==lock["weights_lock"]
        sensor_lock=read(dest/split/"sensor_lock.json");assert lock["sensors"]==sensor_lock["observed"]
    original=folder/"rewards.json";check=read(folder/"verified.json")
    assert check["rewards_sha"]==sha(original) and check["parent"]==PARENT and check["enrolled"]==len(roster)
    raw=read(original)
    rows=raw["rows"] if isinstance(raw,dict) else raw
    assert len(rows)==len(roster)
    cohorts={c["id"]:c for c in roster};out={}
    for r in rows:
        cid=r["id"];c=cohorts[cid];arms=r["arms"];assert set(arms)==set(ARMS) and cid not in out
        goal=[int(arms[a]["goal"]) for a in ARMS]
        assert all(v in (0,1) for v in goal)
        entry={k:[int(arms[a][k]) for a in ARMS] for k in ("steps","pi_calls","passes","inspections")}
        out[cid]=dict(group=c["suite"]+"_"+str(c["task"]),suite=c["suite"],layout=c["layout"],stratum=c["band"],
            goals=goal,reached=bool(r["reached"]),strict=bool(r["strict"]),prefix_equality=r.get("prefix_equality",{}),**entry)
    assert set(out)==set(cohorts)
    save(dest/split/"rewards.json",dict(arms=list(ARMS),rows=out,original_sha256=sha(original),registration=sha(registry)),True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("observe","released"));p.add_argument("split",choices=tuple(EXPECTED))
    p.add_argument("--native",type=Path,default=BASE/"native");p.add_argument("--dest",type=Path,default=OUT)
    args=p.parse_args();{"observe":observe,"released":released}[args.mode](args.native,args.dest,args.split)
